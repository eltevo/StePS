"""Radial sampling diagnostics for spherical zoom loads."""

from dataclasses import dataclass
import sys
from pathlib import Path

import numpy as np

utils = str(Path(__file__).resolve().parents[2] / "Utils")
if utils not in sys.path:
    sys.path.insert(0, utils)
import compactification
from .pds import pds_zoom


@dataclass(frozen=True)
class Target:
    edges: np.ndarray
    masses: np.ndarray
    density: float
    center: object = None
    counts: object = None


def pds_target(params, radius):
    try:
        cfg = pds_zoom.zoom_config(params["zoom_glass"])
        rho = 3 * (float(params["HUBBLE_CONSTANT"]) / 20.738652969925447)**2 / (8 * np.pi) * float(params["OMEGA_M"])
        seed = int(params["RANDSEED"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid PDS zoom generator parameters: {error}") from error
    if cfg is None or not np.isfinite(rho) or rho <= 0:
        raise ValueError("PDS zoom requires an enabled zoom_glass and positive target density")
    meta, rows, _ = pds_zoom.plan_zoom(cfg, radius, seed, rho, "relaxation")
    edges = [row["chi_lo"] * radius for row in rows] + [meta["zoom_radius"], np.pi * radius]
    masses = [row["particle_mass"] for row in rows] + [meta["exterior_particle_mass"]]
    counts = [row["angular_particle_count"] for row in rows] + [meta["exterior_particle_count"]]
    if meta["central_particle_count"]:
        edges.insert(0, 0.)
        masses.insert(0, meta["central_particle_mass"])
        counts.insert(0, meta["central_particle_count"])
    return Target(np.asarray(edges), np.asarray(masses), rho,
                  np.asarray(meta["zoom_center_stereographic_mpc"]), np.asarray(counts)), meta


def pds_radii(positions, center, radius, group):
    qcenter = pds_zoom.stereo_to_quat(center, radius)
    images = pds_zoom.quat_mul(group, qcenter)
    result = np.empty(len(positions))
    for start in range(0, len(positions), 1024):
        q = positions[start:start + 1024, None, :]
        distance = 2 * np.arctan2(np.linalg.norm(q - images, axis=2),
                                  np.linalg.norm(q + images, axis=2))
        result[start:start + len(q)] = radius * np.min(distance, axis=1)
    return result


def spherical_target(params):
    """Reconstruct the spherical generator's shell boundaries and target masses."""
    if params.get("BOUNDARY") != "SPHERICAL":
        raise ValueError("R3 zoom requires SPHERICAL generator parameters")
    try:
        diameter = float(params["D_S"])
        outer = float(params["RSIM"])
        nbin = int(params["NRBINS"])
        nshell = int(params["NSHELL"])
        hubble = float(params["HUBBLE_CONSTANT"])
        omega = float(params["OMEGA_M"])
        mode = params["BIN_MODE"]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid spherical generator parameters: {error}") from error
    if (not all(np.isfinite(v) and v > 0 for v in (diameter, outer, hubble, omega))
            or nbin < 1 or nshell < 1 or nbin != params["NRBINS"] or nshell != params["NSHELL"]):
        raise ValueError("invalid spherical generator dimensions or cosmology")
    rho = 3 * hubble**2 / (8 * np.pi) * 0.0482191394711204**2 * omega
    indices = np.arange(nbin)
    if mode == 1:
        edges = np.asarray(compactification.Calculate_rlimits_i_3D_cvol(
            np.arange(nbin + 1), diameter, nbin, outer), dtype=float)
        masses = np.asarray(compactification.Mass_resolution_i_3D_cvol(
            indices, diameter, nbin, nshell, rho, outer), dtype=float)
        counts = np.full(nbin, nshell, dtype=np.int64)
    elif mode == 0:
        if "RCRIT" not in params or not np.isfinite(params["RCRIT"]) or not 0 < params["RCRIT"] < outer:
            raise ValueError("generator RCRIT must lie within the spherical domain")
        last = nbin * np.pi / (2 * np.arctan(outer / diameter)) - nbin
        critical = compactification.Calculate_i_r(params["RCRIT"], diameter, nbin, last)
        if critical < 1 or critical >= nbin:
            raise ValueError("generator RCRIT does not define a valid central region")
        edges_all = compactification.Calculate_rlimits_i(np.arange(nbin + 1), diameter, nbin, last)
        raw_mass = compactification.Mass_resolution_i_3D(critical, diameter, nbin, nshell, rho, last)
        central_volume = 4 * np.pi / 3 * edges_all[critical]**3
        count = int(central_volume * rho / raw_mass)
        if count < 1:
            raise ValueError("generator central particle count is zero")
        central_mass = central_volume * rho / count
        edges = np.concatenate(([0.], edges_all[critical:]))
        masses = np.concatenate(([central_mass], compactification.Mass_resolution_i_3D(
            np.arange(critical, nbin), diameter, nbin, nshell, rho, last)))
        counts = np.concatenate(([count], np.full(nbin - critical, nshell, dtype=np.int64)))
    else:
        raise ValueError("unsupported spherical generator BIN_MODE")
    if (not np.all(np.isfinite(edges)) or not np.all(np.diff(edges) > 0)
            or not np.all(np.isfinite(masses)) or np.any(masses <= 0)):
        raise ValueError("generator produced invalid spherical target profile")
    return Target(edges, masses, rho, counts=counts)


def cylindrical_target(params):
    """Reconstruct constant-omega cylindrical generator bins and species."""
    if params.get("BOUNDARY") != "CYLINDRICAL":
        raise ValueError("CYLINDRICAL requires CYLINDRICAL generator parameters")
    if params.get("BIN_MODE") != 0:
        raise ValueError("cylindrical generator BIN_MODE 1 is not implemented")
    try:
        diameter, outer, length, critical_radius, hubble, omega = (
            float(params[k]) for k in ("D_S", "RSIM", "LZSIM", "RCRIT", "HUBBLE_CONSTANT", "OMEGA_M"))
        nbin, nshell = (int(params[k]) for k in ("NRBINS", "NSHELL"))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid cylindrical generator parameters: {error}") from error
    if (not all(np.isfinite(v) and v > 0 for v in (diameter, outer, length, critical_radius, hubble, omega))
            or critical_radius >= outer or nbin < 1 or nshell < 1
            or nbin != params["NRBINS"] or nshell != params["NSHELL"]):
        raise ValueError("invalid cylindrical generator dimensions or cosmology")
    rho = 3 * hubble**2 / (8 * np.pi) * 0.0482191394711204**2 * omega
    last = nbin * np.pi / (2 * np.arctan(outer / diameter)) - nbin
    critical = compactification.Calculate_i_r(critical_radius, diameter, nbin, last)
    if critical < 1 or critical >= nbin:
        raise ValueError("generator RCRIT does not define a valid central region")
    edges_all = compactification.Calculate_rlimits_i(np.arange(nbin + 1), diameter, nbin, last)
    raw_mass = compactification.Mass_resolution_i_2D(critical, length, diameter, nbin, nshell, rho, last)
    volume = length * np.pi * edges_all[critical]**2
    count = int(volume * rho / raw_mass)
    if count < 1:
        raise ValueError("generator central particle count is zero")
    edges = np.concatenate(([0.], edges_all[critical:]))
    masses = np.concatenate(([volume * rho / count], compactification.Mass_resolution_i_2D(
        np.arange(critical, nbin), length, diameter, nbin, nshell, rho, last)))
    counts = np.concatenate(([count], np.full(nbin - critical, nshell, dtype=np.int64)))
    if (not np.all(np.isfinite(edges)) or not np.all(np.diff(edges) > 0)
            or not np.all(np.isfinite(masses)) or np.any(masses <= 0)):
        raise ValueError("generator produced invalid cylindrical target profile")
    return Target(edges, masses, rho, counts=counts)


def reconstruct(radii, masses, edges, density, minimum_count=200):
    radii, masses, edges = (np.asarray(v, dtype=float) for v in (radii, masses, edges))
    if (radii.ndim != 1 or masses.shape != radii.shape or edges.ndim != 1 or len(edges) < 2
            or not np.all(np.isfinite(radii)) or np.any(radii < 0)
            or not np.all(np.isfinite(masses)) or np.any(masses <= 0)
            or not np.all(np.isfinite(edges)) or not np.all(np.diff(edges) > 0)
            or not np.isfinite(density) or density <= 0 or minimum_count < 1):
        raise ValueError("invalid radial profile inputs")
    bin_id = np.searchsorted(edges, radii, side="right") - 1
    bin_id[radii == edges[-1]] = len(edges) - 2
    order = np.argsort(bin_id, kind="stable")
    split = np.searchsorted(bin_id[order], np.arange(len(edges)), side="left")
    result = []
    for i in range(len(edges) - 1):
        values = masses[order[split[i]:split[i + 1]]]
        species, counts = np.unique(values, return_counts=True)
        result.append({"lower": float(edges[i]), "upper": float(edges[i + 1]),
                       "count": len(values), "valid": len(values) >= minimum_count,
                       "median_mass": float(np.median(values)) if len(values) else None,
                       "p16_mass": float(np.percentile(values, 16)) if len(values) else None,
                       "p84_mass": float(np.percentile(values, 84)) if len(values) else None,
                       "effective_volume": float(np.mean(values) / density) if len(values) else None,
                       "species": {str(float(m)): int(n) for m, n in zip(species, counts)}})
    return result


def compare(before, after, masses, edges, density, minimum_count=200, target_masses=None):
    before, after, masses, edges = (np.asarray(v, dtype=float) for v in (before, after, masses, edges))
    original = reconstruct(before, masses, edges, density, minimum_count)
    final = reconstruct(after, masses, edges, density, minimum_count)
    if target_masses is not None:
        target_masses = np.asarray(target_masses, dtype=float)
        if (target_masses.shape != (len(original),) or not np.all(np.isfinite(target_masses))
                or np.any(target_masses <= 0)):
            raise ValueError("invalid target mass profile")
    errors, fractions, enclosed, target_before, target_after = [], [], [], [], []
    initial_order, final_order = np.argsort(before), np.argsort(after)
    initial_sum = np.concatenate(([0.], np.cumsum(masses[initial_order])))
    final_sum = np.concatenate(([0.], np.cumsum(masses[final_order])))

    def edge_fraction(radii):
        inside = (radii >= edges[0]) & (radii <= edges[-1])
        values = radii[inside]
        if not len(values):
            return None
        bins = np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2)
        fraction = (values - edges[bins]) / (edges[bins + 1] - edges[bins])
        return float(np.mean((fraction < .02) | (fraction > .98)))

    for i, (first, last) in enumerate(zip(original, final)):
        if target_masses is not None:
            if first["valid"]:
                target_before.append(abs(first["median_mass"] / target_masses[i] - 1))
            if last["valid"]:
                target_after.append(abs(last["median_mass"] / target_masses[i] - 1))
        if not (first["valid"] and last["valid"]):
            continue
        errors.append(abs(last["median_mass"] / first["median_mass"] - 1))
        for species in first["species"].keys() | last["species"].keys():
            fractions.append(abs(first["species"].get(species, 0) / first["count"]
                                 - last["species"].get(species, 0) / last["count"]))
        initial_mass = initial_sum[np.searchsorted(before[initial_order], first["upper"], side="left")]
        final_mass = final_sum[np.searchsorted(after[final_order], first["upper"], side="left")]
        if initial_mass > 0:
            enclosed.append(abs(float(final_mass / initial_mass - 1)))
    return {"valid_bins": len(errors),
            "lost_valid_bins": sum(a["valid"] and not b["valid"] for a, b in zip(original, final)),
            "outside_before": int(np.count_nonzero((before < edges[0]) | (before > edges[-1]))),
            "outside_after": int(np.count_nonzero((after < edges[0]) | (after > edges[-1]))),
            "target_before_median_error": float(np.median(target_before)) if target_before else None,
            "target_after_median_error": float(np.median(target_after)) if target_after else None,
            "target_after_95_error": float(np.percentile(target_after, 95)) if target_after else None,
            "median_absolute_resolution_error": float(np.median(errors)) if errors else None,
            "percentile_95_resolution_error": float(np.percentile(errors, 95)) if errors else None,
            "max_species_fraction_change": max(fractions) if fractions else None,
            "maximum_enclosed_mass_error": max(enclosed) if enclosed else None,
            "shell_edge_fraction_before": edge_fraction(before),
            "shell_edge_fraction_after": edge_fraction(after),
            "before": original, "after": final}
