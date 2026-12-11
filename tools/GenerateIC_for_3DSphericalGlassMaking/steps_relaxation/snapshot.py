"""Single-file snapshot input and coordinate-only atomic output."""

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import sys
import tempfile

import h5py
import numpy as np


@dataclass(frozen=True)
class Snapshot:
    positions: np.ndarray
    masses: np.ndarray
    ids: np.ndarray


def _format(path):
    path = Path(path)
    if path.name.endswith(".0.hdf5"):
        raise ValueError("multi-file HDF5 snapshots are not supported")
    if path.suffix not in (".hdf5", ".dat"):
        raise ValueError("snapshot must be a single .hdf5 or seven-column .dat file")
    return path.suffix


def _inputoutput():
    utils = str(Path(__file__).resolve().parents[2] / "Utils")
    if utils not in sys.path:
        sys.path.insert(0, utils)
    import inputoutput
    return inputoutput


def load(path):
    """Read particle arrays with the shared reader; .dat IDs are row indices."""
    path = Path(path)
    kind = _format(path)
    if kind == ".dat":
        table = np.loadtxt(path, ndmin=2)
        if table.shape[1] != 7:
            raise ValueError(".dat snapshots must contain exactly seven columns")
        # Load_snapshot expects 2-D loadtxt output, so handle its single-row case here.
        if len(table) == 1:
            positions, masses, ids = table[:, :3], table[:, 6], np.arange(1, dtype=np.uint64)
        else:
            positions, masses, ids = _inputoutput().Load_snapshot(
                str(path), RETURN_IDs=True, SILENT=True, DOUBLEPRECISION=True
            )
    else:
        positions, masses, ids = _inputoutput().Load_snapshot(
            str(path), RETURN_IDs=True, SILENT=True, DOUBLEPRECISION=True
        )
    if len(positions) == 0 or positions.shape != (len(masses), 3):
        raise ValueError("snapshot must contain a nonempty N x 3 coordinate array")
    if not np.all(np.isfinite(positions)) or not np.all(np.isfinite(masses)) or np.any(masses <= 0):
        raise ValueError("snapshot positions must be finite and masses finite and positive")
    if len(ids) != len(masses) or len(np.unique(ids)) != len(ids):
        raise ValueError("snapshot particle IDs must be unique")
    return Snapshot(positions, masses, ids)


def write(source, destination, coordinates, allow_overwrite=False):
    """Copy a snapshot and replace coordinates, verifying before atomic publication."""
    source, destination = Path(source), Path(destination)
    kind = _format(source)
    if _format(destination) != kind:
        raise ValueError("input and output snapshot formats must match")
    same = source.resolve() == destination.resolve()
    if destination.exists():
        same = same or os.path.samefile(source, destination)
    if same and not allow_overwrite:
        raise ValueError("output must not overwrite input unless explicitly allowed")
    if destination.exists() and not allow_overwrite:
        raise FileExistsError(f"output already exists: {destination}")
    original = load(source)
    coordinates = np.asarray(coordinates, dtype=np.float64)
    if coordinates.shape != original.positions.shape or not np.all(np.isfinite(coordinates)):
        raise ValueError("output coordinates must be finite and match input shape")
    handle, temporary = tempfile.mkstemp(prefix=".relaxation-", suffix=kind, dir=destination.parent)
    os.close(handle)
    try:
        if kind == ".hdf5":
            shutil.copyfile(source, temporary)
            with h5py.File(temporary, "r+") as f:
                if not isinstance(f.get("PartType1", getlink=True), h5py.HardLink):
                    raise ValueError("PartType1 must be a local HDF5 group")
                group = f["PartType1"]
                if not isinstance(group.get("Coordinates", getlink=True), h5py.HardLink):
                    raise ValueError("Coordinates must be a local HDF5 dataset")
                dataset = group["Coordinates"]
                if (dataset.is_virtual or dataset.id.get_create_plist().get_external_count()
                        or h5py.h5o.get_info(dataset.id).rc != 1
                        or not np.issubdtype(dataset.dtype, np.floating)):
                    raise ValueError("Coordinates must be an unaliased local floating-point HDF5 dataset")
                dataset[...] = coordinates
        else:
            table = np.loadtxt(source, ndmin=2)
            table[:, :3] = coordinates
            np.savetxt(temporary, table, fmt="%.17g")
        saved = load(temporary)
        if not (np.array_equal(saved.ids, original.ids)
                and np.array_equal(saved.masses, original.masses)
                and np.allclose(saved.positions, coordinates, rtol=1e-6, atol=0)):
            raise ValueError("temporary snapshot verification failed")
        if allow_overwrite:
            os.replace(temporary, destination)
        else:
            os.link(temporary, destination)
            os.unlink(temporary)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
