"""Scalar short-range energy primitives; these do not constitute a relaxer."""

import math

import jax
from jax import config
import jax.numpy as jnp
import numpy as np

config.update("jax_enable_x64", True)


def _positive_number(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def homogeneous_t3_spacing(box_lengths, count):
    lengths = np.asarray(box_lengths, dtype=np.float64)
    if lengths.shape != (3,) or not np.all(np.isfinite(lengths)) or np.any(lengths <= 0):
        raise ValueError("box_lengths must contain three finite positive lengths")
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count <= 0:
        raise ValueError("count must be a positive integer")
    return float((np.prod(lengths) / count) ** (1.0 / 3.0))


def homogeneous_pds_spacing(radius, count):
    radius = _positive_number(radius, "radius")
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count <= 0:
        raise ValueError("count must be a positive integer")
    return float((math.pi**2 * radius**3 / (60 * count)) ** (1.0 / 3.0))


def mass_spacing(masses, density):
    masses = np.asarray(masses, dtype=np.float64)
    density = _positive_number(density, "density")
    if not np.all(np.isfinite(masses)) or np.any(masses <= 0):
        raise ValueError("masses must be finite and positive")
    return np.cbrt(masses / density)


def compact_potential(q, q_core, core_strength):
    """Integrated repulsion, evaluated in factored form near the cutoff."""
    remaining = jnp.maximum(1 - q, 0)
    core = jnp.maximum(q_core - q, 0)
    return remaining**4 * (1 + 4 * q) / 20 + core_strength * core**2 / (2 * q_core)


def _pair_energy(distance, pairs, mask, spacing, support_factor, q_core, core_strength):
    h = support_factor * (spacing[pairs[:, 0]] + spacing[pairs[:, 1]]) / 2
    q = distance / h
    return jnp.sum(jnp.where(mask, compact_potential(q, q_core, core_strength), jnp.zeros_like(q)))


def r3_pair_energy(first, second, mask, first_spacing, second_spacing,
                   support_factor, q_core, core_strength):
    """Evaluate an independently differentiable batch of Euclidean pairs."""
    delta = first - second
    delta = jnp.where(mask[:, None], delta, jnp.array([1., 0., 0.], dtype=first.dtype))
    h = support_factor * (first_spacing + second_spacing) / 2
    q = jnp.linalg.norm(delta, axis=1) / h
    return jnp.sum(jnp.where(mask, compact_potential(q, q_core, core_strength), jnp.zeros_like(q)))


def r3_energy(positions, pairs, mask, spacing, support_factor, q_core, core_strength):
    """Evaluate unique pairs in Euclidean space; masked indices must be valid."""
    return r3_pair_energy(positions[pairs[:, 0]], positions[pairs[:, 1]], mask,
                          spacing[pairs[:, 0]], spacing[pairs[:, 1]],
                          support_factor, q_core, core_strength)


def t3_energy(positions, pairs, mask, spacing, lengths, support_factor, q_core, core_strength):
    """Evaluate unique pairs on a rectangular torus; masked indices must be valid."""
    delta = positions[pairs[:, 0]] - positions[pairs[:, 1]]
    delta = delta - lengths * jnp.floor(delta / lengths + 0.5)
    delta = jnp.where(mask[:, None], delta, jnp.array([1., 0., 0.], dtype=positions.dtype))
    distance = jnp.linalg.norm(delta, axis=1)
    return _pair_energy(distance, pairs, mask, spacing, support_factor, q_core, core_strength)

def cylindrical_energy(positions, pairs, mask, spacing, period, support_factor, q_core, core_strength):
    delta = positions[pairs[:, 0]] - positions[pairs[:, 1]]
    dz = delta[:, 2] - period * jnp.floor(delta[:, 2] / period + .5)
    delta = delta.at[:, 2].set(dz)
    delta = jnp.where(mask[:, None], delta, jnp.array([1., 0., 0.], dtype=positions.dtype))
    return _pair_energy(jnp.linalg.norm(delta, axis=1), pairs, mask, spacing,
                        support_factor, q_core, core_strength)


def _quat_mul(a, b):
    scalar = a[..., :1] * b[..., :1] - jnp.sum(a[..., 1:] * b[..., 1:], axis=-1, keepdims=True)
    vector = (a[..., :1] * b[..., 1:] + b[..., :1] * a[..., 1:]
              + jnp.cross(a[..., 1:], b[..., 1:]))
    return jnp.concatenate((scalar, vector), axis=-1)


def _pds_distances(first, second, group, radius, mask):
    images = _quat_mul(group[None, :, :], second[:, None, :])
    nearest = jnp.argmax(jnp.sum(first[:, None, :] * images, axis=-1), axis=1)
    image = images[jnp.arange(first.shape[0]), nearest]
    difference = jnp.where(mask[:, None], first - image, jnp.array([0., 1., 0., 0.], dtype=first.dtype))
    total = jnp.where(mask[:, None], first + image, jnp.array([1., 0., 0., 0.], dtype=first.dtype))
    return 2 * radius * jnp.arctan2(jnp.linalg.norm(difference, axis=1),
                                    jnp.linalg.norm(total, axis=1))


def pds_pair_distance(first, second, group, radius):
    """Quotient geodesic distance for unit quaternions using canonical group actions."""
    return _pds_distances(first, second, group, radius, jnp.ones(first.shape[0], dtype=bool))


def pds_energy(positions, pairs, mask, spacing, group, radius, support_factor,
               q_core, core_strength):
    """Evaluate unique PDS pairs; exact coincidences require preprocessing."""
    distance = _pds_distances(positions[pairs[:, 0]], positions[pairs[:, 1]],
                              group, radius, mask)
    return _pair_energy(distance, pairs, mask, spacing, support_factor, q_core, core_strength)


def pds_streamed_distances(first, second, group, radius, mask):
    """Find quotient images without allocating a pair-by-group tensor."""
    fixed_first = jax.lax.stop_gradient(first)
    fixed_second = jax.lax.stop_gradient(second)

    def select(index, best):
        best_dot, best_index = best
        image = _quat_mul(group[index], fixed_second)
        dot = jnp.sum(fixed_first * image, axis=1)
        replace = dot > best_dot
        return jnp.where(replace, dot, best_dot), jnp.where(replace, index, best_index)

    _, nearest = jax.lax.fori_loop(
        0, group.shape[0], select,
        (jnp.full(first.shape[0], -jnp.inf, dtype=first.dtype),
         jnp.zeros(first.shape[0], dtype=jnp.int64)))
    image = _quat_mul(group[nearest], second)
    difference = jnp.where(mask[:, None], first - image, jnp.array([0., 1., 0., 0.], dtype=first.dtype))
    total = jnp.where(mask[:, None], first + image, jnp.array([1., 0., 0., 0.], dtype=first.dtype))
    return 2 * radius * jnp.arctan2(jnp.linalg.norm(difference, axis=1),
                                    jnp.linalg.norm(total, axis=1))


def pds_streamed_energy(positions, pairs, mask, spacing, group, radius, support_factor,
                        q_core, core_strength):
    distance = pds_streamed_distances(positions[pairs[:, 0]], positions[pairs[:, 1]],
                                      group, radius, mask)
    return _pair_energy(distance, pairs, mask, spacing, support_factor, q_core, core_strength)


def pds_streamed_energy_and_minimum(positions, pairs, mask, spacing, group, radius, support_factor,
                                    q_core, core_strength):
    distance = pds_streamed_distances(positions[pairs[:, 0]], positions[pairs[:, 1]],
                                      group, radius, mask)
    return (_pair_energy(distance, pairs, mask, spacing, support_factor, q_core, core_strength),
            jnp.min(jnp.where(mask, distance, jnp.full_like(distance, jnp.inf))))


@jax.jit
def pds_minimum_distance(positions, pairs, mask, group, radius):
    distances = pds_streamed_distances(positions[pairs[:, 0]], positions[pairs[:, 1]],
                                       group, radius, mask)
    return jnp.min(jnp.where(mask, distances, jnp.full_like(distances, jnp.inf)))
