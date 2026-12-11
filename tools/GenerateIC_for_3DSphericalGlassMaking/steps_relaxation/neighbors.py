"""Correctness-first CPU neighbour search; not the planned device list."""

import numpy as np
from scipy.spatial import cKDTree
from concurrent.futures import ThreadPoolExecutor
import os
from time import perf_counter

from .pds import pds_zoom

_PDS_BATCH_SIZE = 512
_PDS_MAX_BATCH_HITS = 1_000_000
_EUCLIDEAN_BATCH_SIZE = 4096
_EUCLIDEAN_MAX_BATCH_HITS = 1_000_000


def t3_pairs(positions, spacing, lengths, support_factor, skin, max_pairs=1_000_000, workers=4):
    """Return unique T3 pairs within their individual support plus skin.

    The binwise trees avoid querying every particle with the largest spacing.
    This reference implementation rebuilds from scratch and is not a GPU list.
    """
    box = np.asarray(lengths, dtype=np.float64)
    if box.shape != (3,) or not np.all(np.isfinite(box)) or np.any(box <= 0):
        raise ValueError("lengths must contain three finite positive values")
    return _euclidean_pairs(positions, spacing, support_factor, skin, max_pairs, box, workers)


def r3_pairs(positions, spacing, support_factor, skin, max_pairs=1_000_000, workers=4):
    """Return unique Euclidean pairs within their individual support plus skin."""
    return _euclidean_pairs(positions, spacing, support_factor, skin, max_pairs, None, workers)

def cylindrical_pairs(positions, spacing, period, support_factor, skin, max_pairs=1_000_000, workers=4):
    if not np.isfinite(period) or period <= 0:
        raise ValueError("period must be finite and positive")
    return _euclidean_pairs(positions, spacing, support_factor, skin, max_pairs,
                            np.array([0., 0., period]), workers)


def _euclidean_pairs(positions, spacing, support_factor, skin, max_pairs, box, workers):
    x = np.asarray(positions, dtype=np.float64)
    ell = np.asarray(spacing, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3 or not np.all(np.isfinite(x)):
        raise ValueError("positions must be a finite N x 3 array")
    if ell.shape != (len(x),) or not np.all(np.isfinite(ell)) or np.any(ell <= 0):
        raise ValueError("spacing must contain one finite positive value per particle")
    if not np.isfinite(support_factor) or support_factor <= 0:
        raise ValueError("support_factor must be finite and positive")
    if not np.isfinite(skin) or skin <= 0:
        raise ValueError("skin must be finite and positive")
    if isinstance(max_pairs, bool) or not isinstance(max_pairs, (int, np.integer)) or max_pairs < 0:
        raise ValueError("max_pairs must be a nonnegative integer")
    if isinstance(workers, bool) or not isinstance(workers, (int, np.integer)) or (workers < 1 and workers != -1):
        raise ValueError("workers must be -1 or a positive integer")
    if len(x) == 0:
        return np.empty((0, 2), dtype=np.int64)
    if box is not None:
        x = x.copy()
        periodic = box > 0
        x[:, periodic] = np.mod(x[:, periodic], box[periodic])
    logarithms = np.log2(ell)
    bins = np.floor(logarithms - np.min(logarithms)).astype(np.int64)
    trees = []
    for label in np.unique(bins):
        indices = np.flatnonzero(bins == label)
        trees.append((indices, cKDTree(x[indices], boxsize=box), np.max(ell[indices])))
    batches = []
    total = 0

    def query(start, stop, indices, tree, max_spacing):
        radius = support_factor * (ell[start:stop] + max_spacing) / 2 + skin
        counts = tree.query_ball_point(x[start:stop], radius, workers=workers, return_length=True)
        if int(np.sum(counts, dtype=np.int64)) > _EUCLIDEAN_MAX_BATCH_HITS:
            if stop - start == 1:
                raise MemoryError("Euclidean neighbour query exceeds temporary candidate limit")
            middle = (start + stop) // 2
            query(start, middle, indices, tree, max_spacing)
            query(middle, stop, indices, tree, max_spacing)
            return
        if not np.any(counts):
            return
        found = tree.query_ball_point(x[start:stop], radius, workers=workers, return_sorted=False)
        nonempty = np.flatnonzero(counts)
        i = start + np.repeat(nonempty, counts[nonempty])
        j = indices[np.concatenate(found[nonempty]).astype(np.int64, copy=False)]
        keep = j > i
        i, j = i[keep], j[keep]
        delta = x[i] - x[j]
        if box is not None:
            delta[:, periodic] -= box[periodic] * np.floor(delta[:, periodic] / box[periodic] + .5)
        keep = np.linalg.norm(delta, axis=1) <= support_factor * (ell[i] + ell[j]) / 2 + skin
        nonlocal total
        total += int(np.count_nonzero(keep))
        if total > max_pairs:
            raise MemoryError("neighbour pair capacity exceeded; list was not returned")
        if np.any(keep):
            batches.append(np.column_stack((i[keep], j[keep])))

    for indices, tree, max_spacing in trees:
        for start in range(0, len(x), _EUCLIDEAN_BATCH_SIZE):
            query(start, min(start + _EUCLIDEAN_BATCH_SIZE, len(x)), indices, tree, max_spacing)
    if not batches:
        return np.empty((0, 2), dtype=np.int64)
    pairs = np.concatenate(batches)
    return pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]


def pds_pairs(positions, spacing, group, radius, support_factor, skin, max_pairs=1_000_000,
              progress=None, workers=4):
    """CPU candidate list over PDS quotient images, including the requested skin."""
    return _pds_search(positions, spacing, group, radius, support_factor, skin, max_pairs,
                       progress, workers, None)


def pds_pair_stats(positions, spacing, group, radius, support_factor, skin, threshold,
                   max_pairs=1_000_000, progress=None, workers=4):
    """Count close and coincident quotient pairs without retaining a global pair list."""
    if not np.isfinite(threshold) or threshold <= 0 or threshold > 1:
        raise ValueError("threshold must be finite and in (0, 1]")
    return _pds_search(positions, spacing, group, radius, support_factor, skin, max_pairs,
                       progress, workers, threshold)


def _pds_search(positions, spacing, group, radius, support_factor, skin, max_pairs,
                progress, workers, threshold):
    input_dtype = np.asarray(positions).dtype
    tolerance = max(1e-12, 16 * np.finfo(input_dtype).eps) if np.issubdtype(input_dtype, np.floating) else 1e-12
    q = np.asarray(positions, dtype=np.float64)
    ell = np.asarray(spacing, dtype=np.float64)
    group = np.asarray(group, dtype=np.float64)
    original_q, original_group = q, group
    if q.ndim != 2 or q.shape[1] != 4 or not np.all(np.isfinite(q)):
        raise ValueError("positions must be a finite N x 4 array")
    if not np.allclose(np.linalg.norm(q, axis=1), 1, rtol=0, atol=tolerance):
        raise ValueError("positions must be unit quaternions")
    if input_dtype == np.float32:
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
    if group.shape != (120, 4) or not np.all(np.isfinite(group)):
        raise ValueError("group must contain 120 finite quaternions")
    if not np.allclose(np.linalg.norm(group, axis=1), 1, rtol=0, atol=tolerance):
        raise ValueError("group must contain unit quaternions")
    if input_dtype == np.float32:
        group = group / np.linalg.norm(group, axis=1, keepdims=True)
    if ell.shape != (len(q),) or not np.all(np.isfinite(ell)) or np.any(ell <= 0):
        raise ValueError("spacing must contain one finite positive value per particle")
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be finite and positive")
    if not np.isfinite(support_factor) or support_factor <= 0:
        raise ValueError("support_factor must be finite and positive")
    if not np.isfinite(skin) or skin <= 0:
        raise ValueError("skin must be finite and positive")
    if isinstance(max_pairs, bool) or not isinstance(max_pairs, (int, np.integer)) or max_pairs < 0:
        raise ValueError("max_pairs must be a nonnegative integer")
    if isinstance(workers, bool) or not isinstance(workers, (int, np.integer)) or (workers < 1 and workers != -1):
        raise ValueError("workers must be -1 or a positive integer")
    if len(q) == 0:
        return (0, 0) if threshold is not None else np.empty((0, 2), dtype=np.int64)
    padding = 32 * np.finfo(np.float32).eps * radius if input_dtype == np.float32 else 0.
    coincidence_tolerance = 8 * np.finfo(np.float64).eps * radius
    logs = np.log2(ell)
    bins = np.floor(logs - np.min(logs)).astype(np.int64)
    trees = []
    for label in np.unique(bins):
        indices = np.flatnonzero(bins == label)
        trees.append((indices, cKDTree(q[indices]), np.max(ell[indices])))
    batches = []
    total = close_total = coincident_total = 0
    last_progress = perf_counter()
    def query_batch(start, stop, indices, tree, max_spacing):
        images = pds_zoom.quat_mul(group[None, :, :], q[start:stop, None, :]).reshape(-1, 4)
        query_scale = support_factor * (threshold if threshold is not None else 1.)
        query_skin = max(skin, coincidence_tolerance) if threshold is not None else skin
        query_radius = query_scale * (ell[start:stop] + max_spacing) / 2 + query_skin + padding
        chords = np.repeat(2 * np.sin(np.minimum(query_radius / radius, np.pi) / 2) + 2e-12, len(group))
        lengths = tree.query_ball_point(images, chords, workers=1, return_length=True)
        hits = int(np.sum(lengths, dtype=np.int64))
        if hits > _PDS_MAX_BATCH_HITS:
            if stop - start == 1:
                raise MemoryError("PDS neighbour query exceeds temporary candidate limit")
            middle = (start + stop) // 2
            left = query_batch(start, middle, indices, tree, max_spacing)
            right = query_batch(middle, stop, indices, tree, max_spacing)
            if sum(part[2] if threshold is not None else len(part) for part in left + right) > max_pairs:
                raise MemoryError("neighbour pair capacity exceeded; list was not returned")
            return left + right
        if not hits:
            return []
        found = tree.query_ball_point(images, chords, workers=1, return_sorted=False)
        nonempty = np.flatnonzero(lengths)
        image_ids = np.repeat(nonempty, lengths[nonempty])
        i = indices[np.concatenate(found[nonempty]).astype(np.int64, copy=False)]
        j = start + image_ids // len(group)
        keep = i > j
        i, j, image_ids = i[keep], j[keep], image_ids[keep]
        if threshold is not None and input_dtype == np.float32:
            original_images = pds_zoom.quat_mul(original_group[None, :, :],
                                                original_q[start:stop, None, :]).reshape(-1, 4)
            delta = original_q[i] - original_images[image_ids]
            plus = original_q[i] + original_images[image_ids]
        else:
            delta = q[i] - images[image_ids]
            plus = q[i] + images[image_ids]
        angle = 2 * np.arctan2(np.linalg.norm(delta, axis=1), np.linalg.norm(plus, axis=1))
        if threshold is not None:
            distance = radius * angle
            close = distance < threshold * support_factor * (ell[i] + ell[j]) / 2
            coincident = distance <= coincidence_tolerance
            selected = close | coincident
            if not np.any(selected):
                return []
            physical = np.column_stack((j[selected], i[selected]))
            unique, inverse = np.unique(physical, axis=0, return_inverse=True)
            close_per_pair = np.zeros(len(unique), dtype=bool)
            coincident_per_pair = np.zeros(len(unique), dtype=bool)
            np.logical_or.at(close_per_pair, inverse, close[selected])
            np.logical_or.at(coincident_per_pair, inverse, coincident[selected])
            if len(unique) > max_pairs:
                raise MemoryError("neighbour pair capacity exceeded; list was not returned")
            return [(int(np.count_nonzero(close_per_pair)),
                     int(np.count_nonzero(coincident_per_pair)), len(unique))]
        keep = radius * angle <= support_factor * (ell[i] + ell[j]) / 2 + skin + padding
        unique = np.unique(np.stack((j[keep], i[keep]), axis=1), axis=0)
        if len(unique) > max_pairs:
            raise MemoryError("neighbour pair capacity exceeded; list was not returned")
        return [unique]

    def find_batch(start):
        stop = min(start + _PDS_BATCH_SIZE, len(q))
        candidates = []
        for indices, tree, max_spacing in trees:
            candidates.extend(query_batch(start, stop, indices, tree, max_spacing))
            if sum(part[2] if threshold is not None else len(part) for part in candidates) > max_pairs:
                raise MemoryError("neighbour pair capacity exceeded; list was not returned")
        if threshold is not None:
            # Query ranges partition j; spacing bins partition i, so these counts are disjoint.
            return stop, tuple(sum(part[k] for part in candidates) for k in range(3))
        return stop, (np.unique(np.concatenate(candidates), axis=0) if candidates else None)

    def collect(result):
        nonlocal total, close_total, coincident_total, last_progress
        stop, unique = result
        if threshold is not None:
            close, coincident, count = unique
            close_total += close
            coincident_total += coincident
            total += count
            if total > max_pairs:
                raise MemoryError("neighbour pair capacity exceeded; list was not returned")
        elif unique is not None:
            total += len(unique)
            if total > max_pairs:
                raise MemoryError("neighbour pair capacity exceeded; list was not returned")
            batches.append(unique)
        if progress is not None:
            now = perf_counter()
            if now - last_progress >= 5:
                progress(stop, len(q))
                last_progress = now

    starts = range(0, len(q), _PDS_BATCH_SIZE)
    thread_count = (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
                    else os.cpu_count() or 1) if workers == -1 else workers
    thread_count = min(thread_count, len(starts))
    if thread_count == 1:
        for start in starts:
            collect(find_batch(start))
    else:
        with ThreadPoolExecutor(max_workers=thread_count) as executor:
            for offset in range(0, len(starts), thread_count):
                for result in executor.map(find_batch, starts[offset:offset + thread_count]):
                    collect(result)
    if threshold is not None:
        return close_total, coincident_total
    return np.concatenate(batches) if batches else np.empty((0, 2), dtype=np.int64)
