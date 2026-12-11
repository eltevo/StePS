"""Experimental CPU reference FIRE step for homogeneous or variable-spacing T3."""

from dataclasses import dataclass
from time import perf_counter
import jax
import jax.numpy as jnp
import numpy as np

from .energy import pds_streamed_energy, pds_minimum_distance, r3_energy, t3_energy, cylindrical_energy
from .neighbors import pds_pairs, r3_pairs, t3_pairs, cylindrical_pairs
from .pds import pds_zoom


_energy_gradient = jax.jit(jax.value_and_grad(t3_energy))
_r3_energy_gradient = jax.jit(jax.value_and_grad(r3_energy))
_pds_energy_gradient = jax.jit(jax.value_and_grad(pds_streamed_energy))
_cyl_energy_gradient = jax.jit(jax.value_and_grad(cylindrical_energy))


@dataclass(frozen=True)
class FIREState:
    positions: np.ndarray
    velocity: np.ndarray
    timestep: float
    alpha: float
    positive_steps: int
    iteration: int


def t3_initial_state(positions, lengths, timestep=0.01):
    box = np.asarray(lengths, dtype=np.float64)
    if box.shape != (3,) or not np.all(np.isfinite(box)) or np.any(box <= 0):
        raise ValueError("lengths must contain three finite positive values")
    state = r3_initial_state(positions, timestep)
    return FIREState(np.mod(state.positions, box), state.velocity, state.timestep, state.alpha, 0, 0)


def r3_initial_state(positions, timestep=0.01):
    x = np.asarray(positions, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3 or len(x) == 0 or not np.all(np.isfinite(x)):
        raise ValueError("positions must be a nonempty finite N x 3 array")
    if not np.isfinite(timestep) or timestep <= 0:
        raise ValueError("timestep must be finite and positive")
    return FIREState(x.copy(), np.zeros_like(x), float(timestep), .1, 0, 0)

def cylindrical_initial_state(positions, period, timestep=.01):
    if not np.isfinite(period) or period <= 0:
        raise ValueError("period must be finite and positive")
    state = r3_initial_state(positions, timestep)
    state.positions[:, 2] %= period
    return state

def cylindrical_step(state, spacing, period, skin, support_factor=1.8, q_core=.25,
                     core_strength=2.0, max_displacement_fraction=.04, max_pairs=1_000_000, workers=4):
    return _euclidean_step(state, spacing, np.array([0., 0., period], dtype=state.positions.dtype), skin, support_factor,
                           q_core, core_strength, max_displacement_fraction, max_pairs, workers)


def t3_step(state, spacing, lengths, skin, support_factor=1.8, q_core=.25,
            core_strength=2.0, max_displacement_fraction=.04, max_pairs=1_000_000, workers=4):
    """Take one FIRE step, rebuilding the complete CPU candidate list first.

    Exact coincident pairs are rejected until deterministic preprocessing exists.
    """
    return _euclidean_step(state, spacing, np.asarray(lengths, dtype=state.positions.dtype), skin,
                           support_factor, q_core, core_strength, max_displacement_fraction,
                           max_pairs, workers)


def r3_step(state, spacing, skin, support_factor=1.8, q_core=.25, core_strength=2.0,
            max_displacement_fraction=.04, max_pairs=1_000_000, workers=4):
    """Take an unconstrained R3 FIRE step while removing bulk translation."""
    return _euclidean_step(state, spacing, None, skin, support_factor, q_core, core_strength,
                           max_displacement_fraction, max_pairs, workers)


def _euclidean_step(state, spacing, box, skin, support_factor, q_core, core_strength,
                    max_displacement_fraction, max_pairs, workers):
    ell = np.asarray(spacing, dtype=state.positions.dtype)
    if not 0 < q_core < 1 or not np.isfinite(core_strength) or core_strength < 0:
        raise ValueError("invalid potential parameters")
    if not np.isfinite(max_displacement_fraction) or max_displacement_fraction <= 0:
        raise ValueError("max_displacement_fraction must be finite and positive")
    if box is None:
        pairs = r3_pairs(state.positions, ell, support_factor, skin, max_pairs, workers)
    elif box[0] == 0:
        pairs = cylindrical_pairs(state.positions, ell, box[2], support_factor, skin, max_pairs, workers)
    else:
        pairs = t3_pairs(state.positions, ell, box, support_factor, skin, max_pairs, workers)
    if len(pairs):
        delta = state.positions[pairs[:, 0]] - state.positions[pairs[:, 1]]
        if box is not None:
            periodic = box > 0
            delta[:, periodic] -= box[periodic] * np.floor(delta[:, periodic] / box[periodic] + .5)
        if np.any(np.all(delta == 0, axis=1)):
            raise ValueError("coincident particles require preprocessing before FIRE")
    capacity = max(1, 1 << (len(pairs) - 1).bit_length())
    padded = np.zeros((capacity, 2), dtype=np.int64)
    padded[:len(pairs)] = pairs
    mask = np.arange(capacity) < len(pairs)
    args = (jnp.asarray(state.positions), jnp.asarray(padded), jnp.asarray(mask),
            jnp.asarray(ell))
    scalar = state.positions.dtype.type
    potential = (scalar(support_factor), scalar(q_core), scalar(core_strength))
    if box is None:
        value, gradient = _r3_energy_gradient(*args, *potential)
    elif box[0] == 0:
        value, gradient = _cyl_energy_gradient(*args, box[2], *potential)
    else:
        value, gradient = _energy_gradient(*args, jnp.asarray(box), *potential)
    value = float(value)
    force = -np.asarray(gradient)
    if not np.isfinite(value) or not np.all(np.isfinite(force)):
        raise FloatingPointError("nonfinite energy or gradient")
    dt, alpha = state.timestep, state.alpha
    velocity = state.velocity + dt * force
    power = float(np.sum(velocity * force))
    positive_steps = state.positive_steps + 1 if power > 0 else 0
    if power <= 0:
        velocity = np.zeros_like(velocity)
        dt *= .5
        alpha = .1
    else:
        vnorm, fnorm = np.linalg.norm(velocity), np.linalg.norm(force)
        velocity = (1 - alpha) * velocity + alpha * vnorm / fnorm * force
        if positive_steps > 5:
            dt = min(dt * 1.1, .1)
            alpha *= .99
    if box is None or box[0] == 0:
        velocity = velocity - np.mean(velocity, axis=0)
    displacement = dt * velocity
    lengths_moved = np.linalg.norm(displacement, axis=1)
    ratio = np.max(lengths_moved / (max_displacement_fraction * ell))
    if ratio > 1:
        velocity = velocity / ratio
        displacement = displacement / ratio
    positions = state.positions + displacement
    if box is not None:
        periodic = box > 0
        positions[:, periodic] = np.mod(positions[:, periodic], box[periodic])
    if not np.all(np.isfinite(positions)) or not np.all(np.isfinite(velocity)):
        raise FloatingPointError("nonfinite FIRE state")
    result = FIREState(positions, velocity, dt, alpha, positive_steps, state.iteration + 1)
    return result, {"energy": value, "force_norm": float(np.linalg.norm(force)),
                    "power": power, "timestep": dt, "alpha": alpha,
                    "candidate_pairs": len(pairs)}


def pds_initial_state(positions, group, timestep=.01):
    q = np.asarray(positions, dtype=np.float64)
    group = np.asarray(group, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 4 or len(q) == 0 or not np.all(np.isfinite(q)):
        raise ValueError("positions must be a nonempty finite N x 4 array")
    if not np.allclose(np.linalg.norm(q, axis=1), 1, atol=1e-12, rtol=0):
        raise ValueError("PDS positions must be unit quaternions")
    if group.shape != (120, 4) or not np.all(np.isfinite(group)):
        raise ValueError("group must contain 120 finite quaternions")
    if not np.isfinite(timestep) or timestep <= 0:
        raise ValueError("timestep must be finite and positive")
    q = pds_zoom.wrap(q, group)
    return FIREState(q, np.zeros_like(q), float(timestep), .1, 0, 0)


def pds_step(state, spacing, group, radius, support_factor=1.8, q_core=.25,
             core_strength=2.0, max_displacement_fraction=.04, skin=.1,
             max_pairs=1_000_000, progress=None, stage=None, workers=4, max_timestep=.1):
    """Take one PDS FIRE step, rebuilding the complete CPU candidate list first."""
    q = np.asarray(state.positions)
    ell = np.asarray(spacing, dtype=q.dtype)
    group = np.asarray(group, dtype=q.dtype)
    if ell.shape != (len(q),) or not np.all(np.isfinite(ell)) or np.any(ell <= 0):
        raise ValueError("spacing must contain one finite positive value per particle")
    if not np.isfinite(radius) or radius <= 0 or not np.isfinite(support_factor) or support_factor <= 0:
        raise ValueError("radius and support_factor must be finite and positive")
    if not 0 < q_core < 1 or not np.isfinite(core_strength) or core_strength < 0:
        raise ValueError("invalid potential parameters")
    if not np.isfinite(max_displacement_fraction) or max_displacement_fraction <= 0:
        raise ValueError("max_displacement_fraction must be finite and positive")
    if not np.isfinite(max_timestep) or max_timestep <= 0:
        raise ValueError("max_timestep must be finite and positive")
    start = perf_counter()
    pairs = pds_pairs(q, ell, group, radius, support_factor, skin, max_pairs,
                      progress=progress, workers=workers)
    if stage is not None:
        stage(f"  PDS neighbour list built: {len(pairs):,} pairs in {perf_counter() - start:.2f} s; "
              "checking for coincidences")
    start = perf_counter()
    pair_count = len(pairs)
    capacity = max(1, 1 << (pair_count - 1).bit_length())
    padded = np.zeros((capacity, 2), dtype=np.int64)
    padded[:pair_count] = pairs
    mask = np.arange(capacity) < pair_count
    scalar = q.dtype.type
    distance = pds_minimum_distance(jnp.asarray(q), jnp.asarray(padded), jnp.asarray(mask),
                                    jnp.asarray(group), scalar(radius))
    if float(distance) <= radius * (2 * np.arcsin(2 * np.finfo(q.dtype).eps)):
        raise ValueError("coincident or unresolved PDS particles require preprocessing before FIRE")
    if stage is not None:
        stage(f"  PDS coincidence check and pair preparation: {perf_counter() - start:.2f} s")
        stage("  Evaluating PDS energy and gradient (including JAX compilation if needed)")
    start = perf_counter()
    value, gradient = _pds_energy_gradient(
        jnp.asarray(q), jnp.asarray(padded), jnp.asarray(mask), jnp.asarray(ell),
        jnp.asarray(group), scalar(radius), scalar(support_factor), scalar(q_core), scalar(core_strength)
    )
    value = float(value)
    gradient = np.asarray(gradient)
    if stage is not None:
        stage(f"  PDS energy and gradient evaluated in {perf_counter() - start:.2f} s")
    force = -(gradient - np.sum(gradient * q, axis=1)[:, None] * q) / radius**2
    if not np.isfinite(value) or not np.all(np.isfinite(force)):
        raise FloatingPointError("nonfinite PDS energy or gradient")
    dt, alpha = state.timestep, state.alpha
    velocity = state.velocity + dt * force
    power = float(radius**2 * np.sum(velocity * force))
    positive_steps = state.positive_steps + 1 if power > 0 else 0
    if power <= 0:
        velocity = np.zeros_like(velocity)
        dt *= .5
        alpha = .1
    else:
        vnorm, fnorm = np.linalg.norm(velocity), np.linalg.norm(force)
        velocity = (1 - alpha) * velocity + alpha * vnorm / fnorm * force
        if positive_steps > 5:
            dt = min(dt * 1.1, max_timestep)
            alpha *= .99
    velocity -= np.sum(velocity * q, axis=1)[:, None] * q
    delta = dt * velocity
    angle = np.linalg.norm(delta, axis=1)
    ratio = np.max(radius * angle / (max_displacement_fraction * ell))
    if ratio > 1:
        velocity /= ratio
        delta /= ratio
        angle /= ratio
    if np.any(angle >= np.pi / 2):
        raise ValueError("PDS displacement is too large for unambiguous transport")
    moved = np.cos(angle)[:, None] * q + np.sinc(angle / np.pi)[:, None] * delta
    moved /= np.linalg.norm(moved, axis=1)[:, None]
    velocity -= (np.sum(velocity * moved, axis=1) / (1 + np.sum(q * moved, axis=1)))[:, None] * (q + moved)
    nearest = np.argmax(moved @ group.T, axis=1)
    inverse = group[nearest].copy()
    inverse[:, 1:] *= -1
    moved = pds_zoom.quat_mul(inverse, moved)
    velocity = pds_zoom.quat_mul(inverse, velocity)
    if not np.all(np.isfinite(moved)) or not np.all(np.isfinite(velocity)):
        raise FloatingPointError("nonfinite PDS FIRE state")
    result = FIREState(moved, velocity, dt, alpha, positive_steps, state.iteration + 1)
    return result, {"energy": value, "force_norm": float(radius * np.linalg.norm(force)),
                    "power": power, "timestep": dt, "alpha": alpha,
                    "candidate_pairs": pair_count}
