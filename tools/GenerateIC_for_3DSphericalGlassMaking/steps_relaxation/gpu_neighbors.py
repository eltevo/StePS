"""Experimental JAX device cell lists.

Lists are rebuilt before each use. No optimizer step may consume a list until
both occupancy and pair capacities have been checked.
"""

from dataclasses import dataclass
from functools import partial
import itertools
import math
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class PairList:
    pairs: jax.Array
    mask: jax.Array
    cell_growths: int
    pair_growths: int


_OFFSETS = np.asarray(list(itertools.product((-1, 0, 1), repeat=3)), dtype=np.int64)
_PDS_OFFSETS = np.asarray(list(itertools.product((-1, 0, 1), repeat=4)), dtype=np.int64)
_R3_QUERY_BATCH_SIZE = 8192
_PDS_QUERY_BATCH_SIZE = 2048


@jax.jit
def _cell_coordinates(a, b, width):
    origin = jnp.minimum(jnp.min(a, axis=0), jnp.min(b, axis=0))
    return jnp.floor((a - origin) / width), jnp.floor((b - origin) / width)


@jax.jit
def _r3_keys(cells, dims):
    return (cells[..., 0] * dims[1] + cells[..., 1]) * dims[2] + cells[..., 2]


@jax.jit
def _lookup(a_cells, sorted_keys, dims):
    query = a_cells[:, None, :] + jnp.asarray(_OFFSETS)[None, :, :]
    inside = jnp.all((query >= 0) & (query < dims), axis=-1)
    safe = jnp.clip(query, 0, dims - 1)
    query_keys = _r3_keys(safe, dims)
    start = jnp.searchsorted(sorted_keys, query_keys, side="left")
    end = jnp.searchsorted(sorted_keys, query_keys, side="right")
    occupancy = jnp.max(jnp.where(inside, end - start, 0))
    return start, end, inside, occupancy


@partial(jax.jit, static_argnames=("occupancy", "capacity", "same_bin"))
def _materialize(a, b, ell_a, ell_b, ids_a, ids_b, order, start, end, inside,
                 scale, skin, occupancy, capacity, same_bin):
    offsets = jnp.arange(occupancy)
    slots = start[..., None] + offsets
    in_cell = inside[..., None] & (slots < end[..., None])
    safe_slots = jnp.clip(slots, 0, len(b) - 1)
    local_b = order[safe_slots]
    physical_b = ids_b[local_b]
    physical_a = jnp.broadcast_to(ids_a[:, None, None], physical_b.shape)
    delta = a[:, None, None, :] - b[local_b]
    cutoff = scale * (ell_a[:, None, None] + ell_b[local_b]) / 2 + skin
    valid = in_cell & (jnp.linalg.norm(delta, axis=-1) <= cutoff)
    if same_bin:
        valid = valid & (physical_a < physical_b)
    low, high = jnp.minimum(physical_a, physical_b), jnp.maximum(physical_a, physical_b)
    flat = valid.reshape(-1)
    count = jnp.sum(flat, dtype=jnp.int64)
    selected = jnp.nonzero(flat, size=capacity, fill_value=0)[0]
    pairs = jnp.stack((low.reshape(-1)[selected], high.reshape(-1)[selected]), axis=1)
    return pairs, jnp.arange(capacity) < count, count


def r3_pair_batches(positions, spacing, support_factor, skin, initial_occupancy=8,
                    initial_pair_capacity=1024, max_pairs=1_000_000, max_temp_bytes=1 << 30):
    """Yield checked GPU pair batches without retaining earlier batches."""
    if not isinstance(positions, jax.Array) or positions.device().platform != "gpu":
        raise ValueError("positions must be a JAX array on the GPU")
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions must have shape N x 3")
    if positions.dtype not in (jnp.float32, jnp.float64):
        raise ValueError("positions must use float32 or float64")
    ell = np.asarray(spacing, dtype=positions.dtype)
    if ell.shape != (len(positions),) or not np.all(np.isfinite(ell)) or np.any(ell <= 0):
        raise ValueError("spacing must contain one finite positive value per particle")
    if not np.isfinite(support_factor) or support_factor <= 0 or not np.isfinite(skin) or skin <= 0:
        raise ValueError("support_factor and skin must be finite and positive")
    for value, name, minimum in ((initial_occupancy, "initial_occupancy", 1),
                                 (initial_pair_capacity, "initial_pair_capacity", 1),
                                 (max_pairs, "max_pairs", 0), (max_temp_bytes, "max_temp_bytes", 1)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if not bool(np.asarray(jnp.all(jnp.isfinite(positions)))):
        raise ValueError("positions must be finite")
    device = positions.device()
    with jax.default_device(device):
        if len(positions) == 0:
            return
        dtype = positions.dtype
        eps = np.finfo(dtype).eps
        padding = (16 * eps * max(1., float(np.asarray(jnp.max(jnp.abs(positions)))))
                   if dtype == jnp.float32 else 0.)
        scale_device = jnp.asarray(support_factor, dtype=dtype)
        skin_device = jnp.asarray(skin + padding, dtype=dtype)
        logarithms = np.log2(ell)
        labels = np.floor(logarithms - np.min(logarithms)).astype(np.int64)
        groups = [np.flatnonzero(labels == label) for label in np.unique(labels)]
        total_pairs = 0
        for ai, indices_a in enumerate(groups):
            for bi in range(ai, len(groups)):
                indices_b = groups[bi]
                base_estimate = (len(indices_a) + len(indices_b)) * 256
                if base_estimate > max_temp_bytes:
                    raise MemoryError("GPU cell-list temporary memory estimate exceeds limit")
                width = (support_factor * np.max(ell[indices_b]) + skin + padding) * (1 + max(1e-12, 8 * eps))
                if not np.isfinite(width) or width <= 0 or width > np.finfo(dtype).max:
                    raise ValueError("cell width is not finite and positive")
                index_a = jnp.asarray(indices_a)
                index_b = jnp.asarray(indices_b)
                a, b = positions[index_a], positions[index_b]
                cell_a, cell_b = _cell_coordinates(a, b, jnp.asarray(width, dtype=dtype))
                max_cells = np.asarray(jnp.maximum(jnp.max(cell_a, axis=0), jnp.max(cell_b, axis=0)))
                if not np.all(np.isfinite(max_cells)) or np.any(max_cells >= 2**50):
                    raise ValueError("cell coordinates exceed safe floating-point range")
                dims_host = [int(value) + 1 for value in max_cells]
                if dims_host[0] * dims_host[1] * dims_host[2] >= 2**63:
                    raise ValueError("cell key range exceeds int64 capacity")
                dims = jnp.asarray(dims_host, dtype=jnp.int64)
                keys = _r3_keys(cell_b.astype(jnp.int64), dims)
                order = jnp.argsort(keys, kind="stable")
                sorted_keys = keys[order]
                ell_a, ell_b = jnp.asarray(ell[indices_a]), jnp.asarray(ell[indices_b])
                capacity_hint = initial_pair_capacity

                def query_batch(first, last):
                    nonlocal total_pairs, capacity_hint
                    batch_size = last - first
                    if base_estimate + batch_size * 27 * 64 > max_temp_bytes:
                        if batch_size == 1:
                            raise MemoryError("GPU cell-list temporary memory estimate exceeds limit")
                        middle = (first + last) // 2
                        yield from query_batch(first, middle)
                        yield from query_batch(middle, last)
                        return
                    start, end, inside, needed = _lookup(
                        cell_a[first:last].astype(jnp.int64), sorted_keys, dims)
                    occupancy = initial_occupancy
                    cell_growths = 0
                    while occupancy < int(np.asarray(needed)):
                        occupancy *= 2
                        cell_growths += 1
                    estimate = base_estimate + batch_size * 27 * occupancy * 160
                    if estimate + 24 > max_temp_bytes:
                        if batch_size == 1:
                            raise MemoryError("GPU cell-list temporary memory estimate exceeds limit")
                        middle = (first + last) // 2
                        yield from query_batch(first, middle)
                        yield from query_batch(middle, last)
                        return
                    available_capacity = (max_temp_bytes - estimate) // 24
                    capacity = min(capacity_hint, max(1, max_pairs), available_capacity)
                    pair_growths = 0
                    while True:
                        pairs, mask, count = _materialize(
                            a[first:last], b, ell_a[first:last], ell_b, index_a[first:last],
                            index_b, order, start, end, inside, scale_device, skin_device,
                            occupancy, capacity, ai == bi)
                        count_host = int(np.asarray(count))
                        if total_pairs + count_host > max_pairs:
                            raise MemoryError("GPU neighbour pair capacity exceeded; list was not returned")
                        if count_host <= capacity:
                            break
                        if count_host > available_capacity:
                            if batch_size == 1:
                                raise MemoryError("GPU pair-buffer memory estimate exceeds limit")
                            del pairs, mask, count, start, end, inside
                            middle = (first + last) // 2
                            yield from query_batch(first, middle)
                            yield from query_batch(middle, last)
                            return
                        capacity = min(max_pairs, available_capacity,
                                       max(capacity * 2, 1 << (count_host - 1).bit_length()))
                        pair_growths += 1
                    total_pairs += count_host
                    capacity_hint = max(capacity_hint, capacity)
                    if count_host:
                        yield pairs, mask, count_host, cell_growths, pair_growths

                for first in range(0, len(indices_a), _R3_QUERY_BATCH_SIZE):
                    yield from query_batch(first, min(first + _R3_QUERY_BATCH_SIZE, len(indices_a)))


def r3_pairs(positions, spacing, support_factor, skin, initial_occupancy=8,
             initial_pair_capacity=1024, max_pairs=1_000_000, max_temp_bytes=1 << 30):
    """Collect GPU pair batches for callers that need a complete list."""
    output_pairs, output_masks = [], []
    allocated = cell_growths = pair_growths = 0
    for pairs, mask, _, cells, growths in r3_pair_batches(
            positions, spacing, support_factor, skin, initial_occupancy, initial_pair_capacity,
            max_pairs, max_temp_bytes):
        allocated += len(mask) * 17
        if allocated * 2 > max_temp_bytes:
            raise MemoryError("GPU concatenation memory estimate exceeds limit")
        output_pairs.append(pairs)
        output_masks.append(mask)
        cell_growths += cells
        pair_growths += growths
    with jax.default_device(positions.device()):
        if not output_pairs:
            return PairList(jnp.zeros((1, 2), dtype=jnp.int64), jnp.zeros(1, dtype=bool),
                            cell_growths, pair_growths)
        return PairList(jnp.concatenate(output_pairs), jnp.concatenate(output_masks),
                        cell_growths, pair_growths)


@jax.jit
def _pds_keys(cells, dims):
    return ((cells[..., 0] * dims + cells[..., 1]) * dims + cells[..., 2]) * dims + cells[..., 3]


def _pds_relevant_images(min_scalar, group, radius, max_cutoff, eps):
    # Triangle inequality on S^3: d(1,g) <= d(1,x) + d(x,g*y) + d(y,1).
    bound = 2 * np.arccos(np.clip(min_scalar, -1., 1.)) + max_cutoff / radius
    bound += 64 * np.sqrt(eps)
    if bound >= np.pi:
        return group
    group_cosines = group[:, 0] / np.linalg.norm(group, axis=1)
    return group[group_cosines >= np.cos(bound)]


@jax.jit
def _pds_boxes_overlap(target_min, target_max, image, width):
    image_min, image_max = jnp.min(image, axis=0), jnp.max(image, axis=0)
    gap = jnp.maximum(jnp.maximum(target_min - image_max, image_min - target_max), 0)
    return jnp.sum(gap * gap) <= width * width


@jax.jit
def _pds_lookup(query_cells, sorted_keys, dims):
    query = query_cells[:, None, :] + jnp.asarray(_PDS_OFFSETS)[None, :, :]
    inside = jnp.all((query >= 0) & (query < dims), axis=-1)
    keys = _pds_keys(jnp.clip(query, 0, dims - 1), dims)
    start = jnp.searchsorted(sorted_keys, keys, side="left")
    end = jnp.searchsorted(sorted_keys, keys, side="right")
    return start, end, inside, jnp.max(jnp.where(inside, end - start, 0))


@partial(jax.jit, static_argnames=("occupancy", "capacity", "same_bin"))
def _pds_materialize(target, image, target_ell, query_ell, target_ids, query_ids,
                     order, start, end, inside, radius, scale, skin, occupancy, capacity, same_bin):
    slots = start[..., None] + jnp.arange(occupancy)
    in_cell = inside[..., None] & (slots < end[..., None])
    local = order[jnp.clip(slots, 0, len(target) - 1)]
    first = target[local]
    second = image[:, None, None, :]
    angle = 2 * jnp.arctan2(jnp.linalg.norm(first - second, axis=-1),
                            jnp.linalg.norm(first + second, axis=-1))
    cutoff = scale * (target_ell[local] + query_ell[:, None, None]) / 2 + skin
    a = target_ids[local]
    b = jnp.broadcast_to(query_ids[:, None, None], a.shape)
    valid = in_cell & (radius * angle <= cutoff)
    if same_bin:
        valid = valid & (a > b)
    low, high = jnp.minimum(a, b), jnp.maximum(a, b)
    flat = valid.reshape(-1)
    count = jnp.sum(flat, dtype=jnp.int64)
    chosen = jnp.nonzero(flat, size=capacity, fill_value=0)[0]
    pairs = jnp.stack((low.reshape(-1)[chosen], high.reshape(-1)[chosen]), axis=1)
    return pairs, jnp.arange(capacity) < count, count


def pds_pairs(positions, spacing, group, radius, support_factor, skin, initial_occupancy=8,
              initial_pair_capacity=1024, max_pairs=1_000_000, max_temp_bytes=1 << 30,
              progress=None):
    """Experimental GPU quotient cell list; duplicate image pairs are removed."""
    from .energy import _quat_mul

    if not isinstance(positions, jax.Array) or positions.device().platform != "gpu":
        raise ValueError("positions must be a JAX array on the GPU")
    if (positions.ndim != 2 or positions.shape[1] != 4
            or positions.dtype not in (jnp.float32, jnp.float64)):
        raise ValueError("positions must be a float32 or float64 N x 4 GPU array")
    dtype = positions.dtype
    eps = np.finfo(dtype).eps
    ell = np.asarray(spacing, dtype=dtype)
    group = np.asarray(group, dtype=dtype)
    if not bool(np.asarray(jnp.all(jnp.isfinite(positions))
                           & jnp.all(jnp.abs(jnp.linalg.norm(positions, axis=1) - 1) <= max(1e-12, 16 * eps)))):
        raise ValueError("positions must be finite unit quaternions")
    if group.shape != (120, 4) or not np.all(np.isfinite(group)) or not np.allclose(
            np.linalg.norm(group, axis=1), 1, atol=max(1e-12, 16 * eps), rtol=0):
        raise ValueError("group must contain 120 finite unit quaternions")
    if ell.shape != (len(positions),) or not np.all(np.isfinite(ell)) or np.any(ell <= 0):
        raise ValueError("spacing must contain one finite positive value per particle")
    if not np.isfinite(radius) or radius <= 0 or not np.isfinite(support_factor) or support_factor <= 0:
        raise ValueError("radius and support_factor must be finite and positive")
    if not np.isfinite(skin) or skin <= 0:
        raise ValueError("skin must be finite and positive")
    for value, name, minimum in ((initial_occupancy, "initial_occupancy", 1),
                                 (initial_pair_capacity, "initial_pair_capacity", 1),
                                 (max_pairs, "max_pairs", 0), (max_temp_bytes, "max_temp_bytes", 1)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    n = len(positions)
    if n * n >= 2**63:
        raise ValueError("PDS pair key range exceeds int64 capacity")
    with jax.default_device(positions.device()):
        if n == 0:
            return PairList(jnp.zeros((1, 2), dtype=jnp.int64), jnp.zeros(1, dtype=bool), 0, 0)
        labels = np.floor(np.log2(ell) - np.min(np.log2(ell))).astype(np.int64)
        bins = [np.flatnonzero(labels == label) for label in np.unique(labels)]
        radius_device = jnp.asarray(radius, dtype=dtype)
        scale_device = jnp.asarray(support_factor, dtype=dtype)
        padding = 32 * eps * radius if dtype == jnp.float32 else 0.
        min_scalar = float(np.asarray(jnp.min(positions[:, 0] / jnp.linalg.norm(positions, axis=1))))
        group = _pds_relevant_images(min_scalar, group, radius,
                                     support_factor * float(np.max(ell)) + skin + padding, eps)
        groups = jnp.asarray(group)
        skin_device = jnp.asarray(skin + padding, dtype=dtype)
        output_pairs, output_masks = [], []
        allocated = cell_growths = pair_growths = 0
        image_groups_done = 0
        image_groups_total = len(group) * len(bins) * (len(bins) + 1) // 2
        last_progress = perf_counter()
        for ai, target_ids in enumerate(bins):
            for bi in range(ai, len(bins)):
                query_ids = bins[bi]
                max_cutoff = support_factor * (np.max(ell[target_ids]) + np.max(ell[query_ids])) / 2 + skin + padding
                width = ((2 * np.sin(min(max_cutoff / radius, np.pi) / 2) + max(2e-12, 16 * eps))
                         * (1 + max(1e-12, 8 * eps)))
                if not np.isfinite(width) or width <= 0:
                    raise ValueError("PDS cell width is not finite and positive")
                dims = int(math.floor(2. / width)) + 2
                if dims**4 >= 2**63:
                    raise ValueError("PDS cell key range exceeds int64 capacity")
                base_estimate = len(target_ids) * 256 + len(query_ids) * 96
                if base_estimate + allocated > max_temp_bytes:
                    raise MemoryError("GPU PDS cell-list temporary memory estimate exceeds limit")
                target = positions[jnp.asarray(target_ids)]
                target_min, target_max = jnp.min(target, axis=0), jnp.max(target, axis=0)
                width_device = jnp.asarray(width, dtype=dtype)
                target_cells = jnp.clip(jnp.floor((target + 1) / width_device), 0, dims - 1).astype(jnp.int64)
                keys = _pds_keys(target_cells, dims)
                order = jnp.argsort(keys, kind="stable")
                sorted_keys = keys[order]
                for group_index in range(len(group)):
                    if progress is not None and perf_counter() - last_progress >= 5:
                        progress(image_groups_done, image_groups_total)
                        last_progress = perf_counter()
                    image_groups_done += 1
                    image_bin = _quat_mul(groups[group_index], positions[jnp.asarray(query_ids)])
                    if not bool(np.asarray(_pds_boxes_overlap(target_min, target_max, image_bin, width_device))):
                        continue
                    capacity_hint = initial_pair_capacity
                    def query_batch(first, last):
                        nonlocal allocated, cell_growths, pair_growths, capacity_hint
                        ids = query_ids[first:last]
                        lookup_estimate = len(ids) * 81 * 64 + base_estimate
                        if lookup_estimate + allocated > max_temp_bytes:
                            if len(ids) == 1:
                                raise MemoryError("GPU PDS lookup memory estimate exceeds limit")
                            middle = (first + last) // 2
                            query_batch(first, middle)
                            query_batch(middle, last)
                            return
                        image = image_bin[first:last]
                        cells = jnp.clip(jnp.floor((image + 1) / width_device), 0, dims - 1).astype(jnp.int64)
                        cell_start, cell_end, inside, needed = _pds_lookup(cells, sorted_keys, dims)
                        occupancy = initial_occupancy
                        while occupancy < int(np.asarray(needed)):
                            occupancy *= 2
                            cell_growths += 1
                        estimate = len(ids) * 81 * occupancy * 160 + base_estimate
                        if estimate + allocated + 24 > max_temp_bytes:
                            if len(ids) == 1:
                                raise MemoryError("GPU PDS cell-list temporary memory estimate exceeds limit")
                            middle = (first + last) // 2
                            query_batch(first, middle)
                            query_batch(middle, last)
                            return
                        available_capacity = (max_temp_bytes - estimate - allocated) // 24
                        capacity = min(capacity_hint, max(1, max_pairs), available_capacity)
                        while True:
                            pairs, mask, count = _pds_materialize(
                                target, image, jnp.asarray(ell[target_ids]), jnp.asarray(ell[ids]),
                                jnp.asarray(target_ids), jnp.asarray(ids), order, cell_start, cell_end,
                                inside, radius_device, scale_device, skin_device, occupancy, capacity, ai == bi)
                            count = int(np.asarray(count))
                            if count > max_pairs:
                                raise MemoryError("GPU neighbour pair capacity exceeded; list was not returned")
                            if count <= capacity:
                                break
                            if count > available_capacity:
                                if len(ids) == 1:
                                    raise MemoryError("GPU PDS pair-buffer memory estimate exceeds limit")
                                del pairs, mask, cell_start, cell_end, inside
                                middle = (first + last) // 2
                                query_batch(first, middle)
                                query_batch(middle, last)
                                return
                            capacity = min(max_pairs, available_capacity,
                                           max(capacity * 2, 1 << (count - 1).bit_length()))
                            pair_growths += 1
                        if count:
                            output_pairs.append(pairs)
                            output_masks.append(mask)
                            allocated += capacity * 17
                            capacity_hint = max(initial_pair_capacity, 1 << (count - 1).bit_length())
                    for first in range(0, len(query_ids), _PDS_QUERY_BATCH_SIZE):
                        query_batch(first, min(first + _PDS_QUERY_BATCH_SIZE, len(query_ids)))
        if not output_pairs:
            return PairList(jnp.zeros((1, 2), dtype=jnp.int64), jnp.zeros(1, dtype=bool),
                            cell_growths, pair_growths)
        if allocated * 4 > max_temp_bytes:
            raise MemoryError("GPU PDS deduplication memory estimate exceeds limit")
        pairs = jnp.concatenate(output_pairs)
        mask = jnp.concatenate(output_masks)
        keys = jnp.sort(jnp.where(mask, pairs[:, 0] * n + pairs[:, 1], n * n))
        unique = (keys < n * n) & jnp.concatenate((jnp.ones(1, dtype=bool), keys[1:] != keys[:-1]))
        count = int(np.asarray(jnp.sum(unique)))
        if count > max_pairs:
            raise MemoryError("GPU neighbour pair capacity exceeded; list was not returned")
        capacity = max(1, min(max_pairs, 1 << (count - 1).bit_length()))
        selected = keys[jnp.nonzero(unique, size=capacity, fill_value=0)[0]]
        pairs = jnp.stack((selected // n, selected % n), axis=1)
        return PairList(pairs, jnp.arange(capacity) < count, cell_growths, pair_growths)
