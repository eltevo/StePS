"""Experimental relaxation driver and safe restart support."""

import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import yaml

from . import coincidences, config, energy, fire, neighbors, profile, snapshot
from .pds import pds_zoom


class CheckpointError(ValueError):
    pass


def _hash_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_geometry(c, catalog):
    geometry = c["geometry"]
    source = c["input"]["snapshot"]
    metadata = {}
    mass_dtype = np.dtype("float64")
    if source.endswith(".hdf5"):
        with h5py.File(source, "r") as f:
            metadata = dict(f["Header"].attrs)
            mass_dtype = f["PartType1/Masses"].dtype
    manifold = metadata.get("TopologicalManifold")
    if isinstance(manifold, bytes):
        manifold = manifold.decode("utf-8")
    params = {}
    if c["input"]["generator_parameters"]:
        try:
            with open(c["input"]["generator_parameters"], encoding="utf-8") as stream:
                params = yaml.safe_load(stream)
        except yaml.YAMLError as error:
            raise ValueError(f"invalid generator YAML: {error}") from error
        if not isinstance(params, dict):
            raise ValueError("generator parameters must be a mapping")
        zoom = params.get("zoom_glass")
        if zoom is not None and not isinstance(zoom, dict):
            raise ValueError("generator zoom_glass must be a mapping")
    if geometry["type"] in ("R3", "CYLINDRICAL"):
        if manifold:
            raise ValueError("Euclidean geometry is incompatible with snapshot manifold metadata")
        cylindrical = geometry["type"] == "CYLINDRICAL"
        target = profile.cylindrical_target(params) if cylindrical else profile.spherical_target(params)
        if cylindrical:
            periods = [float(params["LZSIM"])]
            periods += [float(v) for v in (geometry["period"], params.get("L")) if v is not None]
            if any(not np.isfinite(v) or v <= 0 or not np.isclose(v, periods[0], rtol=1e-12, atol=0)
                   for v in periods):
                raise ValueError("cylindrical periods are invalid or inconsistent")
            geometry["period"] = periods[0]
        dimensions = 2 if cylindrical else 3
        if np.any(np.linalg.norm(catalog.positions[:, :dimensions], axis=1) > target.edges[-1] * (1 + 1e-12)):
            raise ValueError("input positions exceed generator RSIM")
        _check_species(catalog.masses, target, mass_dtype)
        return energy.mass_spacing(catalog.masses, target.density), None, target
    if geometry["type"] == "T3":
        if not np.all(catalog.masses == catalog.masses[0]):
            raise ValueError("homogeneous T3/PDS inputs require equal masses")
        if manifold:
            raise ValueError("T3 geometry is incompatible with snapshot manifold metadata")
        spacing = energy.homogeneous_t3_spacing(geometry["box_lengths"], len(catalog.masses))
        return np.full(len(catalog.masses), spacing), None, None
    if manifold is not None and manifold != "S^3/I*":
        raise ValueError("PDS geometry is incompatible with snapshot manifold metadata")
    if "PDS_I_star_order" in metadata and metadata["PDS_I_star_order"] != 120:
        raise ValueError("PDS snapshot has an incompatible group order")
    if params and params.get("BOUNDARY") != "PDS":
        raise ValueError("PDS requires PDS generator parameters")
    if "NPART" in params and params["NPART"] != len(catalog.masses):
        raise ValueError("generator NPART does not match the snapshot")
    radii = [value for value in (geometry["curvature_radius"], metadata.get("R_curvature_Mpc"),
                                  params.get("PDS_R_CURV")) if value is not None]
    if not radii:
        raise ValueError("PDS curvature radius is required in geometry, header or generator parameters")
    radius = float(radii[0])
    if not np.isfinite(radius) or radius <= 0 or any(
        not np.isfinite(float(value)) or not np.isclose(float(value), radius, rtol=1e-12, atol=0)
        for value in radii
    ):
        raise ValueError("PDS curvature radii are invalid or inconsistent")
    geometry["curvature_radius"] = radius
    group = pds_zoom.pds_group()
    zoom = params.get("zoom_glass")
    if zoom and zoom.get("enabled"):
        target, meta = profile.pds_target(params, radius)
        if meta["total_particle_count"] != len(catalog.masses):
            raise ValueError("PDS zoom generator particle count does not match snapshot")
        _check_species(catalog.masses, target, mass_dtype)
        return energy.mass_spacing(catalog.masses, target.density), group, target
    if not np.all(catalog.masses == catalog.masses[0]):
        raise ValueError("homogeneous T3/PDS inputs require equal masses")
    return np.full(len(catalog.masses), energy.homogeneous_pds_spacing(radius, len(catalog.masses))), group, None


def _check_species(masses, target, dtype=np.dtype("float64")):
    actual, counts = np.unique(masses, return_counts=True)
    expected, inverse = np.unique(target.masses.astype(dtype).astype(np.float64), return_inverse=True)
    expected_counts = np.zeros(len(expected), dtype=np.int64)
    np.add.at(expected_counts, inverse, target.counts)
    matched_counts = np.zeros(len(expected), dtype=np.int64)
    for mass, count in zip(actual, counts):
        index = np.searchsorted(expected, mass)
        options = np.arange(max(0, index - 1), min(len(expected), index + 1))
        matches = options[np.isclose(expected[options], mass, rtol=1e-10, atol=0)]
        if len(matches) != 1:
            raise ValueError("snapshot mass species do not match generator profile")
        matched_counts[matches[0]] += count
    if not np.array_equal(matched_counts, expected_counts):
        raise ValueError("snapshot mass species counts do not match generator profile")


def _pair_stats(positions, ell, c, group, progress=None, report=None):
    scale = c["spacing"]["eta"] * c["spacing"]["support_factor"]
    threshold = c["validation"]["close_pair_q_threshold"]
    search = c["neighbor_search"]
    if group is None:
        box = c["geometry"]["box_lengths"]
        if c["geometry"]["type"] == "CYLINDRICAL":
            period = c["geometry"]["period"]
            pairs = neighbors.cylindrical_pairs(positions, ell, period, scale, search["skin"], search["max_pairs"], search["workers"])
        elif box is None:
            pairs = neighbors.r3_pairs(positions, ell, scale, search["skin"], search["max_pairs"], search["workers"])
        else:
            box = np.asarray(box)
            pairs = neighbors.t3_pairs(positions, ell, box, scale, search["skin"], search["max_pairs"], search["workers"])
        delta = positions[pairs[:, 0]] - positions[pairs[:, 1]]
        if c["geometry"]["type"] == "CYLINDRICAL":
            delta[:, 2] -= period * np.floor(delta[:, 2] / period + .5)
        elif box is not None:
            delta -= box * np.floor(delta / box + .5)
        distance = np.linalg.norm(delta, axis=1)
    else:
        radius = c["geometry"]["curvature_radius"]
        start = perf_counter()
        if report is not None:
            report(f"  PDS close-pair and coincidence scan on CPU (workers={search['workers']})")
        counts = neighbors.pds_pair_stats(
            positions, ell, group, radius, scale, search["skin"], threshold,
            search["max_pairs"], progress=progress, workers=search["workers"])
        if report is not None:
            report(f"  PDS close-pair and coincidence scan completed in {perf_counter() - start:.2f} s")
        return counts
    h = scale * (ell[pairs[:, 0]] + ell[pairs[:, 1]]) / 2
    coincidence_tolerance = 0 if group is None else 8 * np.finfo(np.float64).eps * radius
    return (int(np.count_nonzero(distance < threshold * h)),
            int(np.count_nonzero(distance <= coincidence_tolerance)))


def _signature(c, input_hash):
    opt = dict(c["optimizer"])
    del opt["iterations"]
    selected = {name: c[name] for name in ("geometry", "spacing", "interaction", "compute",
                                             "neighbor_search", "validation", "random", "radial_profile")}
    selected["optimizer"] = opt
    selected["input_sha256"] = input_hash
    if c["input"]["generator_parameters"]:
        selected["generator_sha256"] = _hash_file(c["input"]["generator_parameters"])
    selected["versions"] = {"jax": jax.__version__, "numpy": np.__version__}
    selected["implementation"] = {
        Path(module.__file__).name: _hash_file(module.__file__)
        for module in (config, energy, fire, neighbors, coincidences, profile, snapshot, pds_zoom,
                       snapshot._inputoutput())
    }
    selected["implementation"]["runner.py"] = _hash_file(__file__)
    if c["compute"]["device"] == "gpu":
        from . import gpu_fire, gpu_neighbors
        selected["implementation"]["gpu_fire.py"] = _hash_file(gpu_fire.__file__)
        selected["implementation"]["gpu_neighbors.py"] = _hash_file(gpu_neighbors.__file__)
    return hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest()


def _atomic_checkpoint(path, state, signature, initial_close, preprocessed, history):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=".relax-checkpoint-", suffix=".hdf5", dir=path.parent)
    os.close(fd)
    try:
        with h5py.File(temporary, "w") as f:
            f.attrs["version"] = 1
            f.attrs["signature"] = signature
            f.attrs["initial_close"] = initial_close
            f.attrs["preprocessed"] = preprocessed
            for key in ("timestep", "alpha", "positive_steps", "iteration"):
                f.attrs[key] = getattr(state, key)
            f["positions"] = state.positions
            f["velocity"] = state.velocity
            f.create_dataset("history", data=json.dumps(history), dtype=h5py.string_dtype("utf-8"))
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _load_checkpoint(path, signature, shape):
    try:
        with h5py.File(path, "r") as f:
            if f.attrs["version"] != 1 or f.attrs["signature"] != signature:
                raise CheckpointError("checkpoint is incompatible with input or configuration")
            positions, velocity = f["positions"][:], f["velocity"][:]
            dt, alpha = float(f.attrs["timestep"]), float(f.attrs["alpha"])
            positive_steps, iteration = int(f.attrs["positive_steps"]), int(f.attrs["iteration"])
            initial_close = int(f.attrs["initial_close"])
            preprocessed = int(f.attrs["preprocessed"])
            raw_history = f["history"][()]
            if isinstance(raw_history, bytes):
                raw_history = raw_history.decode("utf-8")
            history = json.loads(raw_history)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise CheckpointError(f"invalid checkpoint: {error}") from error
    if (positions.shape != shape or velocity.shape != shape or not np.all(np.isfinite(positions))
            or not np.all(np.isfinite(velocity)) or not np.isfinite(dt) or dt <= 0
            or not np.isfinite(alpha) or not 0 <= alpha <= 1 or positive_steps < 0
            or iteration < 0 or initial_close < 0 or preprocessed < 0
            or not isinstance(history, list) or len(history) != iteration):
        raise CheckpointError("invalid checkpoint state")
    fields = ("energy", "force_norm", "power", "timestep", "alpha", "candidate_pairs")
    for index, row in enumerate(history, 1):
        if (not isinstance(row, dict) or set(row) != {"iteration", *fields}
                or row["iteration"] != index or any(
                    isinstance(row[key], bool) or not isinstance(row[key], (int, float))
                    or not np.isfinite(row[key]) for key in fields)):
            raise CheckpointError("invalid checkpoint history")
    return fire.FIREState(positions, velocity, dt, alpha, positive_steps, iteration), initial_close, preprocessed, history


def _write_text(path, text, overwrite):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=".relax-output-", dir=path.parent, text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
        if overwrite:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
            os.unlink(temporary)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _spherical_boundary(previous, state, radius):
    """Scale the whole step to the first sphere crossing, preserving zero drift."""
    old = np.asarray(previous.positions)
    moved = np.asarray(state.positions)
    if np.all(np.linalg.norm(moved, axis=1) <= radius):
        return state
    delta = moved - old
    a = np.sum(delta * delta, axis=1)
    b = 2 * np.sum(old * delta, axis=1)
    c = np.sum(old * old, axis=1) - radius**2
    active = a > 0
    roots = np.ones(len(a))
    roots[active] = (-b[active] + np.sqrt(np.maximum(0, b[active]**2 - 4 * a[active] * c[active]))) / (2 * a[active])
    scale = max(0., min(1., float(np.min(roots))) * (1 - 1e-12))
    positions = previous.positions + (state.positions - previous.positions) * scale
    return fire.FIREState(positions, state.velocity * 0, state.timestep * .5, .1, 0, state.iteration)

def _shell_indices(positions, edges, dimensions):
    radii = np.linalg.norm(np.asarray(positions)[:, :dimensions], axis=1)
    if np.any(radii > edges[-1] * (1 + 1e-12)):
        raise ValueError("positions exceed the outer shell")
    return np.clip(np.searchsorted(edges, radii, side="right") - 1, 0, len(edges) - 2)


def _shell_boundary(state, edges, indices, dimensions, precision=np.finfo(np.float64).eps):
    positions = np.asarray(state.positions).copy()
    velocity = np.asarray(state.velocity).copy()
    radial = positions[:, :dimensions]
    radii = np.linalg.norm(radial, axis=1)
    lower_edge = edges[indices]
    upper_edge = edges[indices + 1]
    margin = np.minimum(32 * precision * upper_edge, (upper_edge - lower_edge) / 4)
    lower = np.where(lower_edge > 0, lower_edge + margin, 0.)
    upper = upper_edge - margin
    clipped = np.clip(radii, lower, upper)
    changed = radii != clipped
    if np.any(changed & (radii == 0)):
        raise ValueError("cannot project a particle at the origin onto a nonzero shell")
    radial[changed] *= (clipped[changed] / radii[changed])[:, None]
    if np.any(changed):
        velocity[changed] = 0
        return fire.FIREState(positions, velocity, state.timestep, state.alpha,
                              state.positive_steps, state.iteration)
    return state


def _pds_shell_boundary(state, edges, indices, center, radius, group, precision, fixed_radii=None):
    """Project onto initial quotient-geodesic shells and reset affected velocities."""
    positions = np.asarray(state.positions).copy()
    velocity = np.asarray(state.velocity).copy()
    dtype = positions.dtype
    group = np.asarray(group, dtype=dtype)
    origin = np.asarray(pds_zoom.stereo_to_quat(center, radius), dtype=dtype)
    orbit = pds_zoom.quat_mul(group, origin)
    edge_values = np.asarray(edges, dtype=dtype)
    for start in range(0, len(positions), 1024):
        x = positions[start:start + 1024]
        selected = indices[start:start + len(x)]
        centers = orbit[np.argmax(x @ orbit.T, axis=1)]
        inverse = centers * np.array([1., -1., -1., -1.], dtype=dtype)
        local = pds_zoom.quat_mul(inverse, x)
        direction_length = np.linalg.norm(local[:, 1:], axis=1)
        radii = dtype.type(radius) * np.arctan2(direction_length, local[:, 0])
        lo, hi = edge_values[selected], edge_values[selected + 1]
        margin = np.minimum(dtype.type(32 * precision * radius), (hi - lo) / dtype.type(4))
        lower = np.where(lo > 0, lo + margin, dtype.type(0))
        clipped = np.clip(radii, lower, hi - margin)
        fixed = selected < len(edges) - 2 if fixed_radii is not None else np.zeros(len(x), dtype=bool)
        if fixed_radii is not None:
            initial = np.asarray(fixed_radii[start:start + len(x)], dtype=dtype)
            clipped[fixed] = np.clip(initial, lower, hi - margin)[fixed]
        changed = (radii != clipped) | fixed
        if np.any(changed & (direction_length == 0) & (clipped > 0)):
            raise ValueError("cannot project a particle at the PDS zoom center onto a nonzero shell")
        if np.any(changed):
            angle = clipped[changed] / dtype.type(radius)
            length = direction_length[changed, None]
            unit = np.divide(local[changed, 1:], length,
                             out=np.zeros_like(local[changed, 1:]), where=length > 0)
            mapped = np.column_stack((np.cos(angle), np.sin(angle)[:, None] * unit))
            projected = pds_zoom.quat_mul(centers[changed], mapped)
            projected /= np.linalg.norm(projected, axis=1, keepdims=True)
            old = x[changed]
            old_velocity = velocity[start:start + len(x)][changed]
            moved_velocity = old_velocity - (
                np.sum(old_velocity * projected, axis=1) /
                (1 + np.sum(old * projected, axis=1)))[:, None] * (old + projected)
            tangent = pds_zoom.quat_mul(centers[changed], np.column_stack(
                (-np.sin(angle), np.cos(angle)[:, None] * unit)))
            moved_velocity -= np.sum(moved_velocity * tangent, axis=1)[:, None] * tangent
            moved_velocity[~fixed[changed] | (angle == 0)] = 0
            nearest = np.argmax(projected @ group.T, axis=1)
            inverse = group[nearest] * np.array([1., -1., -1., -1.], dtype=dtype)
            x[changed] = pds_zoom.quat_mul(inverse, projected)
            velocity[start:start + len(x)][changed] = pds_zoom.quat_mul(inverse, moved_velocity)
    return fire.FIREState(positions, velocity, state.timestep, state.alpha,
                          state.positive_steps, state.iteration)


def run(c, dry_run=False, resume=None):
    def report(message):
        print(message, file=sys.stderr, flush=True)

    def pair_progress(done, total):
        report(f"  PDS neighbour search: {done:,}/{total:,} particles ({100 * done / total:.1f}%)")

    report(f"Preparing {c['geometry']['type']} relaxation on {c['compute']['device'].upper()}")
    report(f"Neighbour search backend: {c['neighbor_search']['backend']}")
    report("Resolved configuration:\n" + yaml.safe_dump(c, sort_keys=False).rstrip())
    start = perf_counter()
    source = Path(c["input"]["snapshot"])
    output = Path(c["output"]["snapshot"])
    allow = c["output"]["allow_overwrite"]
    checkpoint = c["checkpoint"]
    paths = [output, output.with_suffix(".validation.json"), output.with_suffix(".history.csv"),
             output.with_suffix(".resolved.yaml"), output.with_suffix(".mass_resolution.csv")]
    resolved_paths = [p.resolve() for p in paths]
    if len(set(resolved_paths)) != len(paths):
        raise ValueError("output paths collide")
    if source.resolve() in resolved_paths[1:] or (source.resolve() == resolved_paths[0] and not allow):
        raise ValueError("output paths would overwrite the input snapshot")
    generator_path = c["input"]["generator_parameters"]
    if generator_path and Path(generator_path).resolve() in resolved_paths:
        raise ValueError("output paths would overwrite generator parameters")
    if not allow and any(path.exists() for path in paths):
        raise FileExistsError("output or diagnostics already exist")
    if checkpoint["enabled"]:
        cp_path = Path(checkpoint["path"])
        if cp_path.resolve() == source.resolve() or cp_path.resolve() in resolved_paths:
            raise ValueError("checkpoint path must differ from input and output paths")
        if generator_path and cp_path.resolve() == Path(generator_path).resolve():
            raise ValueError("checkpoint path would overwrite generator parameters")
        if cp_path.exists() and (resume is None or cp_path.resolve() != Path(resume).resolve()):
            raise FileExistsError("checkpoint already exists; resume it or select another path")
    if c["compute"]["device"] == "gpu":
        try:
            device = jax.devices("gpu")[0]
            with jax.default_device(device):
                jnp.ones(1, dtype=np.dtype(c["compute"]["precision"])).block_until_ready()
        except (RuntimeError, IndexError) as error:
            raise ValueError(f"requested GPU is unavailable or failed initialization: {error}") from error
    else:
        device = jax.devices("cpu")[0]
    report(f"CPU neighbour search workers: {c['neighbor_search']['workers']}")
    report(f"Device and output checks completed in {perf_counter() - start:.2f} s")
    report(f"Loading snapshot and resolving geometry: {source}")
    start = perf_counter()
    catalog = snapshot.load(source)
    coordinate_precision = np.finfo(np.float64).eps
    if source.suffix == ".hdf5":
        with h5py.File(source, "r") as f:
            coordinate_precision = np.finfo(f["PartType1/Coordinates"].dtype).eps
    coordinate_precision = max(coordinate_precision, np.finfo(c["compute"]["precision"]).eps)
    ell, group, target = _resolve_geometry(c, catalog)
    kind = c["geometry"]["type"]
    if kind == "CYLINDRICAL":
        report(f"Resolved cylindrical period: {c['geometry']['period']}")
    elif kind == "PDS":
        report(f"Resolved PDS curvature radius: {c['geometry']['curvature_radius']}")
    mode = c["optimizer"]["timestep_scale"]
    scaled = kind == "PDS" and (mode == "min_spacing" or (mode == "auto" and target is not None))
    timestep_scale = float(np.min(ell)) if scaled else 1.0
    initial_timestep = c["optimizer"]["timestep"] * timestep_scale
    max_timestep = .1 * timestep_scale
    if not np.isfinite(initial_timestep) or not np.isfinite(max_timestep):
        raise ValueError("PDS FIRE timestep scale is not finite")
    if kind == "PDS":
        report(f"PDS FIRE timestep scale: {'min_spacing' if scaled else 'physical'}; "
               f"factor={timestep_scale:.8g}; initial={initial_timestep:.8g}; max={max_timestep:.8g}")
    dimensions = 2 if kind == "CYLINDRICAL" else 3
    shells = None
    fixed_radii = None
    constraint = c["radial_profile"]["constraint"]
    if constraint == "auto":
        constraint = ("fixed_radius" if kind == "PDS" else "shell") if target is not None else "none"
        c["radial_profile"]["constraint"] = constraint
    if target is not None:
        report(f"Radial profile constraint: {constraint}")
    if constraint == "fixed_radius" and (kind != "PDS" or target is None):
        raise ValueError("fixed_radius requires PDS zoom generator parameters")
    if target is not None and constraint in ("shell", "fixed_radius"):
        if kind == "PDS":
            initial_q = pds_zoom.stereo_to_quat(catalog.positions, c["geometry"]["curvature_radius"])
            radii = profile.pds_radii(initial_q, target.center, c["geometry"]["curvature_radius"], group)
            shells = np.clip(np.searchsorted(target.edges, radii, side="right") - 1, 0, len(target.edges) - 2)
            if constraint == "fixed_radius":
                fixed_radii = radii
        else:
            shells = _shell_indices(catalog.positions, target.edges, dimensions)

    def shell_indices(positions):
        if kind != "PDS":
            return _shell_indices(positions, target.edges, dimensions)
        radii = profile.pds_radii(positions, target.center, c["geometry"]["curvature_radius"], group)
        return np.clip(np.searchsorted(target.edges, radii, side="right") - 1, 0, len(target.edges) - 2)

    def constrain_shells(state):
        if kind == "PDS":
            return _pds_shell_boundary(state, target.edges, shells, target.center,
                                       c["geometry"]["curvature_radius"], group, coordinate_precision,
                                       fixed_radii)
        return _shell_boundary(state, target.edges, shells, dimensions, coordinate_precision)
    spacing = float(ell[0]) if np.all(ell == ell[0]) else None
    input_hash = _hash_file(source)
    signature = _signature(c, input_hash)
    if c["geometry"]["type"] == "R3":
        state = fire.r3_initial_state(catalog.positions, c["optimizer"]["timestep"])
    elif kind == "CYLINDRICAL":
        state = fire.cylindrical_initial_state(catalog.positions, c["geometry"]["period"],
                                               c["optimizer"]["timestep"])
    elif group is None:
        state = fire.t3_initial_state(catalog.positions, c["geometry"]["box_lengths"], c["optimizer"]["timestep"])
    else:
        state = fire.pds_initial_state(pds_zoom.stereo_to_quat(
            catalog.positions, c["geometry"]["curvature_radius"]), group, initial_timestep)
    report(f"Loaded {len(ell):,} particles and initialized geometry in {perf_counter() - start:.2f} s")
    if resume:
        report(f"Loading checkpoint: {resume}")
        start = perf_counter()
        state, initial_close, preprocessed, history = _load_checkpoint(resume, signature, state.positions.shape)
        if state.iteration > c["optimizer"]["iterations"]:
            raise CheckpointError("checkpoint iteration exceeds requested iterations")
        if preprocessed > len(ell) or state.positive_steps > state.iteration:
            raise CheckpointError("checkpoint counters are invalid")
        if c["geometry"]["type"] == "R3":
            if np.any(np.linalg.norm(state.positions, axis=1) > target.edges[-1] * (1 + 1e-12)):
                raise CheckpointError("checkpoint positions are outside the spherical domain")
        elif kind == "CYLINDRICAL":
            if (np.any(np.linalg.norm(state.positions[:, :2], axis=1) > target.edges[-1] * (1 + 1e-12))
                    or not np.all((state.positions[:, 2] >= 0) & (state.positions[:, 2] < c["geometry"]["period"]))):
                raise CheckpointError("checkpoint positions are outside the cylindrical domain")
        elif group is None:
            box = np.asarray(c["geometry"]["box_lengths"])
            if not np.all((state.positions >= 0) & (state.positions < box)):
                raise CheckpointError("checkpoint positions are outside the T3 box")
        else:
            tolerance = max(1e-12, 32 * np.finfo(c["compute"]["precision"]).eps)
            velocity_scale = max(1., float(np.max(np.abs(state.velocity))))
            if (not np.allclose(np.linalg.norm(state.positions, axis=1), 1, atol=tolerance, rtol=0)
                    or not np.allclose(np.sum(state.positions * state.velocity, axis=1), 0,
                                       atol=tolerance * velocity_scale, rtol=0)
                    or not np.allclose(pds_zoom.wrap(state.positions, group), state.positions,
                                       atol=tolerance, rtol=0)):
                raise CheckpointError("checkpoint PDS positions or velocities are invalid")
        if shells is not None and not np.array_equal(shell_indices(state.positions), shells):
            raise CheckpointError("checkpoint positions violate their initial shells")
        if fixed_radii is not None:
            checkpoint_radii = profile.pds_radii(
                state.positions, target.center, c["geometry"]["curvature_radius"], group)
            fixed_mask = shells < len(target.edges) - 2
            tolerance = 64 * coordinate_precision * c["geometry"]["curvature_radius"]
            if np.any(np.abs(checkpoint_radii[fixed_mask] - fixed_radii[fixed_mask]) > tolerance):
                raise CheckpointError("checkpoint positions violate their fixed PDS zoom radii")
        report(f"Resumed at iteration {state.iteration} in {perf_counter() - start:.2f} s")
    elif not dry_run:
        report("Measuring initial close pairs")
        start = perf_counter()
        initial_close, initial_coincident = _pair_stats(
            state.positions, ell, c, group, progress=pair_progress, report=report)
        report(f"Initial close pairs: {initial_close:,} ({perf_counter() - start:.2f} s)")
        report("Checking and preprocessing coincident particles")
        start = perf_counter()
        if c["geometry"]["type"] == "R3":
            state, preprocessed = coincidences.r3(state, ell, catalog.ids, c["random"]["seed"],
                                                   target.edges[-1])
        elif kind == "CYLINDRICAL":
            state, preprocessed = coincidences.cylindrical(
                state, ell, catalog.ids, c["random"]["seed"], c["geometry"]["period"])
        elif group is None:
            state, preprocessed = coincidences.t3(state, ell, catalog.ids, c["random"]["seed"],
                                                   c["geometry"]["box_lengths"])
        elif initial_coincident:
            state, preprocessed = coincidences.pds(state, ell, catalog.ids, c["random"]["seed"],
                                                   group, c["geometry"]["curvature_radius"],
                                                   progress=pair_progress, workers=c["neighbor_search"]["workers"])
        else:
            preprocessed = 0
            report("  No PDS coincidences found; no additional search needed")
        history = []
        if shells is not None:
            state = constrain_shells(state)
        report(f"Coincidence preprocessing: {preprocessed:,} particles ({perf_counter() - start:.2f} s)")
    if dry_run:
        report("Estimating neighbour count from a sample")
        start = perf_counter()
        count = min(len(ell), 64)
        scale = c["spacing"]["eta"] * c["spacing"]["support_factor"]
        search = c["neighbor_search"]
        if c["geometry"]["type"] == "R3":
            sample = neighbors.r3_pairs(state.positions[:count], ell[:count], scale,
                                        search["skin"], search["max_pairs"], search["workers"])
        elif kind == "CYLINDRICAL":
            sample = neighbors.cylindrical_pairs(state.positions[:count], ell[:count], c["geometry"]["period"],
                                                 scale, search["skin"], search["max_pairs"], search["workers"])
        elif group is None:
            sample = neighbors.t3_pairs(state.positions[:count], ell[:count], c["geometry"]["box_lengths"],
                                        scale, search["skin"], search["max_pairs"], search["workers"])
        else:
            sample = neighbors.pds_pairs(state.positions[:count], ell[:count], group,
                                         c["geometry"]["curvature_radius"], scale,
                                         search["skin"], search["max_pairs"], workers=search["workers"])
        estimate = len(sample) * len(ell) * (len(ell) - 1) / (count * (count - 1)) if count > 1 else 0
        print(f"Validated {len(ell)} particles; geometry={c['geometry']['type']}; "
              f"spacing_min={np.min(ell):.8g}; spacing_max={np.max(ell):.8g}; "
              f"sample_pairs={len(sample)}; extrapolated_pairs={estimate:.0f} (rough estimate)")
        report(f"Dry-run estimate completed in {perf_counter() - start:.2f} s")
        return 0
    interaction, opt, search = c["interaction"], c["optimizer"], c["neighbor_search"]
    kwargs = dict(support_factor=c["spacing"]["eta"] * c["spacing"]["support_factor"],
                  q_core=interaction["q_core"], core_strength=interaction["core_strength"],
                  max_displacement_fraction=opt["max_displacement_fraction"],
                  skin=search["skin"], max_pairs=search["max_pairs"])
    dtype = np.dtype(c["compute"]["precision"])
    converted_spacing = ell.astype(dtype)
    if not np.all(np.isfinite(converted_spacing)) or np.any(converted_spacing <= 0):
        raise ValueError(f"spacing cannot be represented in {dtype}")
    scalars = [kwargs["support_factor"], kwargs["skin"], kwargs["q_core"],
               kwargs["max_displacement_fraction"], opt["timestep"]]
    if kind == "PDS":
        scalars.extend((c["geometry"]["curvature_radius"], initial_timestep, max_timestep))
    elif kind == "CYLINDRICAL":
        scalars.append(c["geometry"]["period"])
    elif kind == "T3":
        scalars.extend(c["geometry"]["box_lengths"])
    if (any(not np.isfinite(value) or value > np.finfo(dtype).max or dtype.type(value) == 0
            for value in scalars) or dtype.type(kwargs["q_core"]) >= 1
            or kwargs["core_strength"] > np.finfo(dtype).max
            or (kwargs["core_strength"] > 0 and dtype.type(kwargs["core_strength"]) == 0)):
        raise ValueError(f"positive geometry or optimizer parameter cannot be represented in {dtype}")
    optimizer_group = group.astype(dtype) if group is not None else None
    state = fire.FIREState(np.asarray(state.positions, dtype=dtype),
                           np.asarray(state.velocity, dtype=dtype), state.timestep,
                           state.alpha, state.positive_steps, state.iteration)
    if not np.all(np.isfinite(state.positions)) or not np.all(np.isfinite(state.velocity)):
        raise ValueError(f"FIRE state cannot be represented in {dtype}")
    if kind == "PDS" and dtype == np.float32 and not resume:
        positions = state.positions / np.linalg.norm(state.positions, axis=1, keepdims=True)
        positions = pds_zoom.wrap(positions, optimizer_group)
        state = fire.FIREState(positions, state.velocity, state.timestep, state.alpha,
                               state.positive_steps, state.iteration)
    if shells is not None and (not resume or kind != "PDS"):
        state = constrain_shells(state)
    report(f"FIRE arithmetic precision: {c['compute']['precision']}")
    if c["compute"]["device"] == "gpu":
        from . import gpu_fire
        state = fire.FIREState(jax.device_put(state.positions, device), jax.device_put(state.velocity, device),
                               state.timestep, state.alpha, state.positive_steps, state.iteration)
        pds_neighbor_cache = (gpu_fire._PDSNeighborCache()
                              if kind == "PDS" and target is None else None)
        if kind == "PDS" and shells is not None:
            gpu_shells = jax.device_put(shells, device)
            gpu_edges = jax.device_put(np.asarray(target.edges, dtype=dtype), device)
            gpu_fixed_radii = (jax.device_put(np.asarray(fixed_radii, dtype=dtype), device)
                               if fixed_radii is not None else None)
    report(f"Starting FIRE: iteration {state.iteration + 1} to {opt['iterations']}")
    optimization_start = perf_counter()
    with jax.default_device(device):
        while state.iteration < opt["iterations"]:
            report(f"FIRE iteration {state.iteration + 1}/{opt['iterations']}: preparing neighbours and updating")
            start = perf_counter()
            previous = state
            if c["geometry"]["type"] == "R3":
                if c["compute"]["device"] == "gpu":
                    state, metrics = gpu_fire.r3_step(state, ell, **kwargs,
                        max_temp_bytes=search["max_temp_bytes"], initial_occupancy=search["initial_occupancy"],
                        initial_pair_capacity=search["initial_pair_capacity"])
                    metrics.pop("cell_growths")
                    metrics.pop("pair_growths")
                else:
                    state, metrics = fire.r3_step(state, ell, workers=search["workers"], **kwargs)
                if shells is None:
                    state = _spherical_boundary(previous, state, target.edges[-1])
            elif kind == "CYLINDRICAL":
                state, metrics = fire.cylindrical_step(state, ell, c["geometry"]["period"],
                                                       workers=search["workers"], **kwargs)
            elif group is None:
                state, metrics = fire.t3_step(state, ell, c["geometry"]["box_lengths"],
                                               workers=search["workers"], **kwargs)
            else:
                if c["compute"]["device"] == "gpu":
                    state, metrics = gpu_fire.pds_step(state, converted_spacing, optimizer_group, c["geometry"]["curvature_radius"],
                        **kwargs, max_temp_bytes=search["max_temp_bytes"],
                        initial_occupancy=search["initial_occupancy"],
                        initial_pair_capacity=search["initial_pair_capacity"], stage=report,
                        max_timestep=max_timestep, neighbor_cache=pds_neighbor_cache)
                    metrics.pop("cell_growths")
                    metrics.pop("pair_growths")
                else:
                    state, metrics = fire.pds_step(state, converted_spacing, optimizer_group, c["geometry"]["curvature_radius"],
                                                   **kwargs, progress=pair_progress, stage=report,
                                                   workers=search["workers"], max_timestep=max_timestep)
            if shells is not None:
                if kind == "PDS" and c["compute"]["device"] == "gpu":
                    state = gpu_fire.pds_shell_boundary(
                        state, gpu_edges, gpu_shells, target.center, c["geometry"]["curvature_radius"],
                        group, coordinate_precision, gpu_fixed_radii)
                else:
                    state = constrain_shells(state)
                if c["compute"]["device"] == "gpu" and kind != "PDS":
                    state = fire.FIREState(jax.device_put(state.positions, device), jax.device_put(state.velocity, device),
                                           state.timestep, state.alpha, state.positive_steps, state.iteration)
            history.append({"iteration": state.iteration, **metrics})
            report(f"FIRE iteration {state.iteration}/{opt['iterations']} completed in "
                   f"{perf_counter() - start:.2f} s; candidate pairs: {metrics['candidate_pairs']:,}; "
                   f"energy: {metrics['energy']:.6g}")
            if checkpoint["enabled"] and (state.iteration % checkpoint["interval_iterations"] == 0
                                           or state.iteration == opt["iterations"]):
                report(f"Writing checkpoint: {checkpoint['path']}")
                start = perf_counter()
                _atomic_checkpoint(checkpoint["path"], state, signature, initial_close, preprocessed, history)
                report(f"Checkpoint written in {perf_counter() - start:.2f} s")
    report(f"FIRE phase completed in {perf_counter() - optimization_start:.2f} s")
    report(f"Writing output snapshot: {output}")
    start = perf_counter()
    if group is None:
        coordinates = np.asarray(state.positions)
    else:
        q = np.asarray(state.positions)
        if dtype == np.float32:
            q = q.astype(np.float64)
            q /= np.linalg.norm(q, axis=1, keepdims=True)
            q = pds_zoom.wrap(q, group)
        coordinates = pds_zoom.quat_to_stereo(q, c["geometry"]["curvature_radius"])
    if kind == "CYLINDRICAL" and source.suffix == ".hdf5":
        with h5py.File(source, "r") as f:
            dtype = f["PartType1/Coordinates"].dtype
        period = c["geometry"]["period"]
        upper = np.asarray(period, dtype=dtype)
        if float(upper) >= period:
            upper = np.nextafter(upper, np.asarray(-np.inf, dtype=dtype))
        coordinates = np.array(coordinates, copy=True)
        coordinates[:, 2] = np.minimum(coordinates[:, 2], float(upper))
    snapshot.write(source, output, coordinates, allow_overwrite=allow)
    stored = snapshot.load(output).positions
    report(f"Snapshot written and read back in {perf_counter() - start:.2f} s")
    report("Validating final geometry and close pairs")
    start = perf_counter()
    if c["geometry"]["type"] == "R3":
        final_positions = stored
        domain_valid = bool(np.all(np.linalg.norm(stored, axis=1) <= target.edges[-1] * (1 + 1e-12)))
    elif kind == "CYLINDRICAL":
        final_positions = stored
        domain_valid = bool(np.all(np.linalg.norm(stored[:, :2], axis=1) <= target.edges[-1] * (1 + 1e-12))
                            and np.all((stored[:, 2] >= 0) & (stored[:, 2] < c["geometry"]["period"])))
    elif group is None:
        final_positions = stored
        box = np.asarray(c["geometry"]["box_lengths"])
        domain_valid = bool(np.all(stored >= 0) and np.all(stored < box))
    else:
        final_positions = pds_zoom.stereo_to_quat(stored, c["geometry"]["curvature_radius"])
        domain_valid = bool(np.allclose(pds_zoom.wrap(final_positions, group), final_positions,
                                        rtol=0, atol=1e-12))
    final_close, final_coincident = _pair_stats(final_positions, ell, c, group,
                                                progress=pair_progress, report=report)
    reduction = (initial_close - final_close) / initial_close if initial_close else (1.0 if final_close == 0 else 0.0)
    passed = (reduction >= c["validation"]["required_close_pair_reduction"]
              and (initial_close > 0 or final_close == 0) and final_coincident == 0 and domain_valid)
    shell_violations = None
    fixed_radius_error = None
    fixed_radius_tolerance = None
    if shells is not None:
        final_shells = shell_indices(final_positions)
        shell_violations = int(np.count_nonzero(final_shells != shells))
        passed = passed and shell_violations == 0
        if fixed_radii is not None:
            final_radii = profile.pds_radii(final_positions, target.center, c["geometry"]["curvature_radius"], group)
            fixed_mask = shells < len(target.edges) - 2
            fixed_radius_error = (float(np.max(np.abs(final_radii[fixed_mask] - fixed_radii[fixed_mask])))
                                  if np.any(fixed_mask) else 0.)
            fixed_radius_tolerance = 64 * coordinate_precision * c["geometry"]["curvature_radius"]
            passed = passed and fixed_radius_error <= fixed_radius_tolerance
    report(f"Geometry and close-pair validation completed in {perf_counter() - start:.2f} s")
    required_reduction = c["validation"]["required_close_pair_reduction"]
    close_passed = reduction >= required_reduction and (initial_close > 0 or final_close == 0)
    report(f"  Close-pair reduction: {'PASS' if close_passed else 'FAIL'} "
           f"(q < {c['validation']['close_pair_q_threshold']:.6g}; "
           f"{initial_close:,} -> {final_close:,}; {reduction:.2%}, required {required_reduction:.2%})")
    report(f"  Coincident pairs: {'PASS' if final_coincident == 0 else 'FAIL'} ({final_coincident:,})")
    report(f"  Domain: {'PASS' if domain_valid else 'FAIL'}")
    if shell_violations is not None:
        report(f"  Initial-shell constraint: {'PASS' if shell_violations == 0 else 'FAIL'} "
               f"({shell_violations:,} violations)")
    if fixed_radius_error is not None:
        report(f"  Fixed zoom radii: {'PASS' if fixed_radius_error <= fixed_radius_tolerance else 'FAIL'} "
               f"(maximum error {fixed_radius_error:.6g} Mpc; limit {fixed_radius_tolerance:.6g} Mpc)")
    radial = None
    if target is not None:
        report("Validating radial mass-resolution profile")
        start = perf_counter()
        if group is None:
            before_r = np.linalg.norm(catalog.positions[:, :dimensions], axis=1)
            after_r = np.linalg.norm(final_positions[:, :dimensions], axis=1)
        else:
            before_q = pds_zoom.stereo_to_quat(catalog.positions, c["geometry"]["curvature_radius"])
            before_r = profile.pds_radii(before_q, target.center, c["geometry"]["curvature_radius"], group)
            after_r = profile.pds_radii(final_positions, target.center, c["geometry"]["curvature_radius"], group)
        thresholds = c["radial_profile"]
        radial = profile.compare(before_r, after_r, catalog.masses, target.edges, target.density,
                                 thresholds["minimum_particles_per_bin"], target.masses)
        edge_before = radial["shell_edge_fraction_before"]
        edge_after = radial["shell_edge_fraction_after"]
        if edge_before is not None and edge_after is not None:
            report(f"  Particles within 2% of a shell edge: {edge_before:.2%} -> {edge_after:.2%}")
            if edge_after > edge_before + .05 and edge_after > 2 * edge_before:
                report("  WARNING: shell-edge accumulation increased substantially; "
                       "inspect radial structure before using this load.")
        valid = (radial["valid_bins"] > 0 and radial["lost_valid_bins"] == 0
                 and radial["outside_before"] == 0 and radial["outside_after"] == 0)
        if not valid:
            report(f"  Radial bins: FAIL (valid={radial['valid_bins']}, "
                   f"lost={radial['lost_valid_bins']}, outside before={radial['outside_before']}, "
                   f"outside after={radial['outside_after']})")
        for metric, setting in (("median_absolute_resolution_error", "median_absolute_resolution_error"),
                                ("percentile_95_resolution_error", "percentile_95_resolution_error"),
                                ("target_after_median_error", "median_absolute_resolution_error"),
                                ("target_after_95_error", "percentile_95_resolution_error"),
                                ("maximum_enclosed_mass_error", "maximum_enclosed_mass_error"),
                                ("max_species_fraction_change", "maximum_species_fraction_change")):
            metric_valid = radial[metric] is not None and radial[metric] <= thresholds[setting]
            if not metric_valid:
                report(f"  Radial {metric}: FAIL (value={radial[metric]}, limit={thresholds[setting]})")
            valid = valid and metric_valid
        radial["status"] = "passed" if valid else "failed"
        passed = passed and valid
        report(f"Radial profile validation {radial['status']} in {perf_counter() - start:.2f} s")
    summary = {"status": "passed" if passed else "failed", "geometry": c["geometry"]["type"],
               "particles": len(ell), "spacing": spacing, "iterations": state.iteration,
               "initial_close_pairs": initial_close, "final_close_pairs": final_close,
               "final_coincident_pairs": final_coincident, "domain_valid": domain_valid,
               "preprocessed_coincident_particles": preprocessed,
               "close_pair_reduction": reduction, "input_sha256": input_hash,
               "run_signature_sha256": signature, "device": c["compute"]["device"], "profile": radial,
               "shell_constraint_violations": shell_violations,
               "maximum_fixed_radius_error_mpc": fixed_radius_error,
               "fixed_radius_tolerance_mpc": fixed_radius_tolerance}
    report("Writing validation and history files")
    start = perf_counter()
    _write_text(paths[1], json.dumps(summary, indent=2) + "\n", allow)
    import io
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=list(history[0]))
    writer.writeheader()
    writer.writerows(history)
    _write_text(paths[2], text.getvalue(), allow)
    _write_text(paths[3], yaml.safe_dump(c, sort_keys=False), allow)
    if radial is not None:
        text = io.StringIO(newline="")
        fields = ["lower", "upper", "target_mass", "stage", "count", "valid", "median_mass",
                  "p16_mass", "p84_mass", "effective_volume", "species"]
        writer = csv.DictWriter(text, fieldnames=fields)
        writer.writeheader()
        for stage in ("before", "after"):
            for row, mass in zip(radial[stage], target.masses):
                writer.writerow({**row, "target_mass": mass, "stage": stage,
                                 "species": json.dumps(row["species"], sort_keys=True)})
        _write_text(paths[4], text.getvalue(), allow)
    report(f"Diagnostics written in {perf_counter() - start:.2f} s; validation: {summary['status']}")
    return 0 if passed else 3
