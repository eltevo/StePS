"""Experimental JAX GPU FIRE steps for R3 and PDS loads."""

import jax
import jax.numpy as jnp
import numpy as np
from time import perf_counter
from functools import partial

from .energy import r3_pair_energy, pds_streamed_energy_and_minimum, _quat_mul
from .fire import FIREState
from .gpu_neighbors import _pds_relevant_images, r3_pair_batches, pds_pairs


class _PDSNeighborCache:
    def __init__(self):
        self.pairs = None
        self.positions = None
        self.key = None
        self.spacing = None
        self.group = None
        self.energy_group = None
        self.displacement_bound = 0.


@jax.jit
def _pds_shell_projection(positions, velocity, indices, fixed_radii, has_fixed,
                          edges, origin, group, radius, precision):
    orbit = _quat_mul(group, origin)
    batch_size = 4096
    count = positions.shape[0]
    padding = (-count) % batch_size
    positions = jnp.pad(positions, ((0, padding), (0, 0))).reshape(-1, batch_size, 4)
    velocity = jnp.pad(velocity, ((0, padding), (0, 0))).reshape(-1, batch_size, 4)
    indices = jnp.pad(indices, (0, padding)).reshape(-1, batch_size)
    fixed_radii = jnp.pad(fixed_radii, (0, padding)).reshape(-1, batch_size)
    signs = jnp.array([1., -1., -1., -1.], dtype=positions.dtype)

    def project(batch):
        x, v, shell, original_radius = batch
        centers = orbit[jnp.argmax(x @ orbit.T, axis=1)]
        local = _quat_mul(centers * signs, x)
        length = jnp.linalg.norm(local[:, 1:], axis=1)
        radii = radius * jnp.arctan2(length, local[:, 0])
        lo, hi = edges[shell], edges[shell + 1]
        margin = jnp.minimum(32 * precision * radius, (hi - lo) / 4)
        lower = jnp.where(lo > 0, lo + margin, 0)
        fixed = has_fixed & (shell < len(edges) - 2)
        clipped = jnp.where(fixed, jnp.clip(original_radius, lower, hi - margin),
                            jnp.clip(radii, lower, hi - margin))
        changed = (radii != clipped) | fixed
        invalid = jnp.any(changed & (length == 0) & (clipped > 0))
        angle = clipped / radius
        direction = local[:, 1:] / jnp.where(length > 0, length, 1)[:, None]
        mapped = jnp.concatenate((jnp.cos(angle)[:, None], jnp.sin(angle)[:, None] * direction), axis=1)
        projected = _quat_mul(centers, mapped)
        projected /= jnp.where(jnp.linalg.norm(projected, axis=1) > 0,
                               jnp.linalg.norm(projected, axis=1), 1)[:, None]
        transported = v - (jnp.sum(v * projected, axis=1) /
                           (1 + jnp.sum(x * projected, axis=1)))[:, None] * (x + projected)
        tangent = _quat_mul(centers, jnp.concatenate(
            (-jnp.sin(angle)[:, None], jnp.cos(angle)[:, None] * direction), axis=1))
        transported -= jnp.sum(transported * tangent, axis=1)[:, None] * tangent
        transported = jnp.where((fixed & (angle != 0))[:, None], transported, 0)
        nearest = jnp.argmax(projected @ group.T, axis=1)
        inverse = group[nearest] * signs
        projected = _quat_mul(inverse, projected)
        transported = _quat_mul(inverse, transported)
        return (jnp.where(changed[:, None], projected, x),
                jnp.where(changed[:, None], transported, v), invalid)

    x, v, invalid = jax.lax.map(project, (positions, velocity, indices, fixed_radii))
    return x.reshape(-1, 4)[:count], v.reshape(-1, 4)[:count], jnp.any(invalid)


def pds_shell_boundary(state, edges, indices, center, radius, group, precision, fixed_radii=None):
    """Apply quotient shell constraints in bounded GPU batches."""
    from .pds import pds_zoom
    dtype = state.positions.dtype
    with jax.default_device(state.positions.device()):
        x, v, invalid = _pds_shell_projection(
            state.positions, state.velocity, jnp.asarray(indices),
            jnp.asarray(fixed_radii, dtype=dtype) if fixed_radii is not None
            else jnp.zeros(len(indices), dtype=dtype), fixed_radii is not None,
            jnp.asarray(edges, dtype=dtype),
            jnp.asarray(pds_zoom.stereo_to_quat(center, radius), dtype=dtype),
            jnp.asarray(group, dtype=dtype), jnp.asarray(radius, dtype=dtype),
            jnp.asarray(precision, dtype=dtype))
        if bool(invalid):
            raise ValueError("cannot project a particle at the PDS zoom center onto a nonzero shell")
        return FIREState(x, v, state.timestep, state.alpha, state.positive_steps, state.iteration)


@partial(jax.jit, donate_argnums=(0,))
def _accumulate_r3(gradient, positions, ell, pairs, mask, support_factor, q_core, core_strength):
    first, second = positions[pairs[:, 0]], positions[pairs[:, 1]]
    value, (first_gradient, second_gradient) = jax.value_and_grad(
        r3_pair_energy, argnums=(0, 1))(
            first, second, mask, ell[pairs[:, 0]], ell[pairs[:, 1]],
            support_factor, q_core, core_strength)
    coincident = jnp.any(mask & jnp.all(first == second, axis=1))
    gradient = gradient.at[pairs[:, 0]].add(first_gradient)
    gradient = gradient.at[pairs[:, 1]].add(second_gradient)
    return gradient, value, coincident


@jax.jit
def _advance(positions, velocity, timestep, alpha, positive_steps, ell, gradient,
             max_displacement_fraction):
    force = -gradient
    velocity = velocity + timestep * force
    power = jnp.sum(velocity * force)
    positive = power > 0
    count = jnp.where(positive, positive_steps + 1, 0)
    norm_v, norm_f = jnp.linalg.norm(velocity), jnp.linalg.norm(force)
    direction = norm_v / jnp.where(norm_f > 0, norm_f, 1) * force
    mixed = (1 - alpha) * velocity + alpha * direction
    velocity = jnp.where(positive, mixed, jnp.zeros_like(velocity))
    timestep = jnp.where(positive, jnp.where(count > 5, jnp.minimum(timestep * 1.1, .1),
                                             timestep), timestep * .5)
    alpha = jnp.where(positive, jnp.where(count > 5, alpha * .99, alpha),
                      jnp.asarray(.1, dtype=alpha.dtype))
    velocity = velocity - jnp.mean(velocity, axis=0)
    displacement = timestep * velocity
    ratio = jnp.maximum(1., jnp.max(jnp.linalg.norm(displacement, axis=1)
                                     / (max_displacement_fraction * ell)))
    velocity = velocity / ratio
    positions = positions + displacement / ratio
    return positions, velocity, timestep, alpha, count, jnp.linalg.norm(force), power


def r3_initial_state(positions, timestep=.01):
    if not isinstance(positions, jax.Array) or positions.device().platform != "gpu":
        raise ValueError("positions must be a JAX array on the GPU")
    if (positions.ndim != 2 or positions.shape[1] != 3 or len(positions) == 0
            or positions.dtype not in (jnp.float32, jnp.float64)
            or not bool(np.asarray(jnp.all(jnp.isfinite(positions))))):
        raise ValueError("positions must be a nonempty finite float32 or float64 N x 3 GPU array")
    if not np.isfinite(timestep) or timestep <= 0:
        raise ValueError("timestep must be finite and positive")
    with jax.default_device(positions.device()):
        return FIREState(positions, jnp.zeros_like(positions), float(timestep), .1, 0, 0)


def r3_step(state, spacing, skin, support_factor=1.8, q_core=.25, core_strength=2.0,
            max_displacement_fraction=.04, initial_occupancy=8, initial_pair_capacity=1024,
            max_pairs=1_000_000, max_temp_bytes=1 << 30):
    """Rebuild and validate the GPU list, then take one unconstrained FIRE step."""
    if not 0 < q_core < 1 or not np.isfinite(core_strength) or core_strength < 0:
        raise ValueError("invalid potential parameters")
    if not np.isfinite(max_displacement_fraction) or max_displacement_fraction <= 0:
        raise ValueError("max_displacement_fraction must be finite and positive")
    with jax.default_device(state.positions.device()):
        ell = jnp.asarray(spacing, dtype=state.positions.dtype)
        gradient = jnp.zeros_like(state.positions)
        value = jnp.asarray(0., dtype=state.positions.dtype)
        pair_count = cell_growths = pair_growths = 0
        scale = jnp.asarray(support_factor, dtype=state.positions.dtype)
        core = jnp.asarray(q_core, dtype=state.positions.dtype)
        strength = jnp.asarray(core_strength, dtype=state.positions.dtype)
        for pairs, mask, count, cells, growths in r3_pair_batches(
                state.positions, spacing, support_factor, skin, initial_occupancy,
                initial_pair_capacity, max_pairs, max_temp_bytes):
            gradient, batch_value, coincident = _accumulate_r3(
                gradient, state.positions, ell, pairs, mask, scale, core, strength)
            if bool(np.asarray(coincident)):
                raise ValueError("coincident particles require preprocessing before FIRE")
            value = value + batch_value
            pair_count += count
            cell_growths += cells
            pair_growths += growths
        x, v, dt, alpha, count, norm, power = _advance(
            state.positions, state.velocity, jnp.asarray(state.timestep, dtype=ell.dtype),
            jnp.asarray(state.alpha, dtype=ell.dtype), state.positive_steps,
            ell, gradient, jnp.asarray(max_displacement_fraction, dtype=ell.dtype)
        )
        if not bool(np.asarray(jnp.all(jnp.isfinite(x)) & jnp.all(jnp.isfinite(v))
                               & jnp.isfinite(value) & jnp.isfinite(dt) & jnp.isfinite(alpha)
                               & jnp.isfinite(norm) & jnp.isfinite(power))):
            raise FloatingPointError("nonfinite GPU FIRE state, energy or gradient")
        result = FIREState(x, v, float(dt), float(alpha), int(count), state.iteration + 1)
        metrics = {"energy": float(value), "force_norm": float(norm), "power": float(power),
                   "timestep": float(dt), "alpha": float(alpha),
                   "candidate_pairs": pair_count,
                   "cell_growths": cell_growths, "pair_growths": pair_growths}
        return result, metrics


@jax.jit
def _advance_pds(q, velocity, timestep, alpha, positive_steps, ell, pairs, mask, group, energy_group,
                 radius, support_factor, q_core, core_strength, max_displacement_fraction, max_timestep):
    (value, minimum_distance), gradient = jax.value_and_grad(pds_streamed_energy_and_minimum, has_aux=True)(
        q, pairs, mask, ell, energy_group, radius, support_factor, q_core, core_strength)
    force = -(gradient - jnp.sum(gradient * q, axis=1)[:, None] * q) / radius**2
    velocity = velocity + timestep * force
    power = radius**2 * jnp.sum(velocity * force)
    positive = power > 0
    count = jnp.where(positive, positive_steps + 1, 0)
    norm_v, norm_f = jnp.linalg.norm(velocity), jnp.linalg.norm(force)
    mixed = (1 - alpha) * velocity + alpha * norm_v / jnp.where(norm_f > 0, norm_f, 1) * force
    velocity = jnp.where(positive, mixed, jnp.zeros_like(velocity))
    timestep = jnp.where(positive, jnp.where(count > 5, jnp.minimum(timestep * 1.1, max_timestep),
                                             timestep), timestep * .5)
    alpha = jnp.where(positive, jnp.where(count > 5, alpha * .99, alpha),
                      jnp.asarray(.1, dtype=alpha.dtype))
    velocity -= jnp.sum(velocity * q, axis=1)[:, None] * q
    delta = timestep * velocity
    angle = jnp.linalg.norm(delta, axis=1)
    ratio = jnp.maximum(1., jnp.max(radius * angle / (max_displacement_fraction * ell)))
    velocity, delta, angle = velocity / ratio, delta / ratio, angle / ratio
    moved = jnp.cos(angle)[:, None] * q + jnp.sinc(angle / jnp.pi)[:, None] * delta
    moved /= jnp.linalg.norm(moved, axis=1)[:, None]
    velocity -= (jnp.sum(velocity * moved, axis=1) / (1 + jnp.sum(q * moved, axis=1)))[:, None] * (q + moved)
    nearest = jnp.argmax(moved @ group.T, axis=1)
    inverse = group[nearest] * jnp.array([1., -1., -1., -1.], dtype=q.dtype)
    return (_quat_mul(inverse, moved), _quat_mul(inverse, velocity), timestep, alpha, count,
            value, radius * jnp.linalg.norm(force), power, jnp.max(angle), minimum_distance)


def pds_step(state, spacing, group, radius, skin, support_factor=1.8, q_core=.25,
             core_strength=2.0, max_displacement_fraction=.04, initial_occupancy=8,
             initial_pair_capacity=1024, max_pairs=1_000_000, max_temp_bytes=1 << 30,
             stage=None, max_timestep=.1, neighbor_cache=None):
    """Take a GPU PDS FIRE step, optionally reusing a checked candidate list."""
    if not 0 < q_core < 1 or not np.isfinite(core_strength) or core_strength < 0:
        raise ValueError("invalid potential parameters")
    if not np.isfinite(max_displacement_fraction) or max_displacement_fraction <= 0:
        raise ValueError("max_displacement_fraction must be finite and positive")
    if not np.isfinite(max_timestep) or max_timestep <= 0:
        raise ValueError("max_timestep must be finite and positive")
    start = perf_counter()
    key = (id(spacing), id(group), radius, support_factor, skin, initial_occupancy,
           initial_pair_capacity, max_pairs, max_temp_bytes)
    reuse = (neighbor_cache is not None and neighbor_cache.positions is state.positions
             and neighbor_cache.key == key and 2 * neighbor_cache.displacement_bound < skin
             and np.array_equal(neighbor_cache.spacing, spacing)
             and np.array_equal(neighbor_cache.group, group))
    if reuse:
        pairs = neighbor_cache.pairs
        energy_group = neighbor_cache.energy_group
        if stage is not None:
            stage(f"  Reusing GPU PDS neighbour list; displacement bound "
                  f"{neighbor_cache.displacement_bound:.6g} / {skin / 2:.6g}")
    else:
        if neighbor_cache is not None:
            neighbor_cache.pairs = None
            neighbor_cache.positions = None
            neighbor_cache.key = None
            neighbor_cache.spacing = None
            neighbor_cache.group = None
            neighbor_cache.energy_group = None
            neighbor_cache.displacement_bound = 0.
        progress = None if stage is None else lambda done, total: stage(
            f"  GPU PDS neighbour search: {done:,}/{total:,} image-bin groups")
        pairs = pds_pairs(state.positions, spacing, group, radius, support_factor, skin,
                          initial_occupancy, initial_pair_capacity, max_pairs, max_temp_bytes, progress)
        energy_group = group
        if neighbor_cache is not None:
            min_scalar = float(np.asarray(jnp.min(
                state.positions[:, 0] / jnp.linalg.norm(state.positions, axis=1))))
            # A reused list permits at most skin/2 of quotient movement per particle.
            eps = np.finfo(state.positions.dtype).eps
            max_cutoff = max(support_factor * float(np.max(spacing)),
                             radius * (2 * np.arcsin(2 * eps))) + skin
            energy_group = _pds_relevant_images(
                min_scalar, group, radius, max_cutoff, eps)
        if stage is not None:
            stage(f"  GPU PDS neighbour list built: {int(jnp.sum(pairs.mask)):,} pairs in "
                  f"{perf_counter() - start:.2f} s")
    start = perf_counter()
    with jax.default_device(state.positions.device()):
        dtype = state.positions.dtype
        group_device = jnp.asarray(group, dtype=dtype)
        radius_device = jnp.asarray(radius, dtype=dtype)
        if stage is not None:
            stage("  Evaluating GPU PDS energy, gradient and coincidence check "
                  "(including JAX compilation if needed)")
        start = perf_counter()
        x, v, dt, alpha, count, value, norm, power, angle, distance = _advance_pds(
            state.positions, state.velocity, jnp.asarray(state.timestep, dtype=dtype),
            jnp.asarray(state.alpha, dtype=dtype), state.positive_steps,
            jnp.asarray(spacing, dtype=dtype), pairs.pairs, pairs.mask, group_device,
            jnp.asarray(energy_group, dtype=dtype), radius_device,
            jnp.asarray(support_factor, dtype=dtype), jnp.asarray(q_core, dtype=dtype),
            jnp.asarray(core_strength, dtype=dtype), jnp.asarray(max_displacement_fraction, dtype=dtype),
            jnp.asarray(max_timestep, dtype=dtype))
        if float(distance) <= radius * (2 * np.arcsin(2 * np.finfo(dtype).eps)):
            raise ValueError("coincident or unresolved PDS particles require preprocessing before FIRE")
        if float(angle) >= np.pi / 2:
            raise ValueError("PDS displacement is too large for unambiguous transport")
        if not bool(np.asarray(jnp.all(jnp.isfinite(x)) & jnp.all(jnp.isfinite(v))
                               & jnp.isfinite(value) & jnp.isfinite(dt) & jnp.isfinite(alpha)
                               & jnp.isfinite(norm) & jnp.isfinite(power))):
            raise FloatingPointError("nonfinite GPU PDS FIRE state, energy or gradient")
        if stage is not None:
            stage(f"  GPU PDS energy, gradient and update: {perf_counter() - start:.2f} s")
        result = FIREState(x, v, float(dt), float(alpha), int(count), state.iteration + 1)
        if neighbor_cache is not None:
            old_bound = neighbor_cache.displacement_bound if reuse else 0.
            rounding = 32 * np.finfo(dtype).eps * radius
            neighbor_cache.pairs = pairs
            neighbor_cache.positions = result.positions
            neighbor_cache.key = key
            if not reuse:
                neighbor_cache.spacing = np.array(spacing, copy=True)
                neighbor_cache.group = np.array(group, copy=True)
                neighbor_cache.energy_group = np.array(energy_group, copy=True)
            neighbor_cache.displacement_bound = old_bound + float(angle) * radius + rounding
        metrics = {"energy": float(value), "force_norm": float(norm), "power": float(power),
                   "timestep": float(dt), "alpha": float(alpha),
                   "candidate_pairs": int(jnp.sum(pairs.mask)),
                   "cell_growths": pairs.cell_growths, "pair_growths": pairs.pair_growths}
        return result, metrics
