"""Deterministic, bounded preprocessing of geometrically coincident particles."""

import hashlib

import numpy as np

from . import fire, neighbors
from .pds import pds_zoom


def _direction(seed, particle_id, attempt, dimension):
    digest = hashlib.sha256(f"{seed}:{int(particle_id)}:{attempt}".encode("ascii")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    vector = rng.normal(size=dimension)
    return vector / np.linalg.norm(vector)


def _run(state, ell, ids, seed, find, perturb):
    ell = np.asarray(ell, dtype=np.float64)
    ids = np.asarray(ids)
    if ell.shape != (len(state.positions),) or ids.shape != ell.shape or len(np.unique(ids)) != len(ids):
        raise ValueError("preprocessing requires one unique ID and spacing per particle")
    if state.iteration != 0:
        raise ValueError("coincidence preprocessing must run before optimization")
    positions = state.positions.copy()
    changed = set()
    for attempt in range(5):
        indices = find(positions)
        if not len(indices):
            return fire.FIREState(positions, np.zeros_like(positions), state.timestep,
                                  state.alpha, state.positive_steps, state.iteration), len(changed)
        changed.update(map(int, indices))
        for i in indices:
            positions[i] = perturb(positions[i], ell[i] * 1e-6, _direction(seed, ids[i], attempt, positions.shape[1]))
    if len(find(positions)):
        raise ValueError("could not separate coincident particles within preprocessing displacement limit")
    return fire.FIREState(positions, np.zeros_like(positions), state.timestep,
                          state.alpha, state.positive_steps, state.iteration), len(changed)


def t3(state, ell, ids, seed, lengths):
    box = np.asarray(lengths, dtype=np.float64)

    def find(positions):
        _, inverse, counts = np.unique(positions, axis=0, return_inverse=True, return_counts=True)
        return np.flatnonzero(counts[inverse] > 1)

    def perturb(position, distance, direction):
        return np.mod(position + distance * direction, box)

    return _run(state, ell, ids, seed, find, perturb)

def cylindrical(state, ell, ids, seed, period):
    def find(positions):
        _, inverse, counts = np.unique(positions, axis=0, return_inverse=True, return_counts=True)
        return np.flatnonzero(counts[inverse] > 1)

    def perturb(position, distance, direction):
        result = position + distance * direction
        result[2] %= period
        return result

    return _run(state, ell, ids, seed, find, perturb)


def r3(state, ell, ids, seed, radius):
    def find(positions):
        _, inverse, counts = np.unique(positions, axis=0, return_inverse=True, return_counts=True)
        return np.flatnonzero(counts[inverse] > 1)

    def perturb(position, distance, direction):
        candidate = position + distance * direction
        if np.linalg.norm(candidate) > radius:
            candidate = position - distance * direction
        if np.linalg.norm(candidate) > radius:
            raise ValueError("cannot separate a boundary coincidence within the spherical domain")
        return candidate

    return _run(state, ell, ids, seed, find, perturb)


def pds(state, ell, ids, seed, group, radius, progress=None, workers=4):
    group = np.asarray(group)

    def find(positions):
        pairs = neighbors.pds_pairs(positions, np.ones(len(positions)), group, radius, 1e-300,
                                    8 * np.finfo(np.float64).eps * radius, progress=progress, workers=workers)
        affected = set()
        for i, j in pairs:
            images = pds_zoom.quat_mul(group, positions[j])
            if np.min(np.linalg.norm(positions[i] - images, axis=1)) == 0:
                affected.update((int(i), int(j)))
        return np.asarray(sorted(affected), dtype=np.int64)

    def perturb(position, distance, direction):
        tangent = direction - np.dot(direction, position) * position
        tangent /= np.linalg.norm(tangent)
        angle = distance / radius
        moved = np.cos(angle) * position + np.sin(angle) * tangent
        moved /= np.linalg.norm(moved)
        return pds_zoom.wrap(moved, group)

    return _run(state, ell, ids, seed, find, perturb)
