"""Strict configuration for the experimental relaxation CLI."""

import copy
import math
from pathlib import Path

import yaml


DEFAULTS = {
    "schema_version": 1,
    "input": {"snapshot": None, "generator_parameters": None},
    "output": {"snapshot": None, "allow_overwrite": False},
    "geometry": {"type": None, "box_lengths": None, "curvature_radius": None, "period": None},
    "spacing": {"eta": 1.0, "support_factor": 1.8},
    "interaction": {"kernel": "integrated_compact_repulsion", "q_core": .25,
                    "core_strength": 2.0, "mobility": "equal"},
    "compute": {"backend": "jax", "device": "cpu", "precision": "float64"},
    "optimizer": {"method": "fire", "iterations": 100, "max_displacement_fraction": .04,
                  "timestep": .01, "timestep_scale": "auto"},
    "neighbor_search": {"backend": "auto", "skin": .1,
                        "max_pairs": 1_000_000, "max_temp_bytes": 1073741824,
                        "initial_occupancy": 8, "initial_pair_capacity": 1024, "workers": 4},
    "radial_profile": {"constraint": "auto", "minimum_particles_per_bin": 200,
                       "median_absolute_resolution_error": .01,
                       "percentile_95_resolution_error": .03,
                       "maximum_enclosed_mass_error": .01,
                       "maximum_species_fraction_change": .03},
    "random": {"seed": 145983, "deterministic": True},
    "checkpoint": {"enabled": False, "path": None, "interval_iterations": 10},
    "validation": {"close_pair_q_threshold": .25, "required_close_pair_reduction": .90},
}


def _merge(default, supplied, path=""):
    if not isinstance(supplied, dict):
        raise ValueError(f"{path or 'configuration'} must be a mapping")
    result = copy.deepcopy(default)
    for key, value in supplied.items():
        name = f"{path}.{key}" if path else str(key)
        if key not in default:
            raise ValueError(f"unknown or unsupported setting: {name}")
        if isinstance(default[key], dict):
            result[key] = _merge(default[key], value, name)
        else:
            result[key] = value
    return result


def _number(value, name, minimum=0, strict=True):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < minimum or (strict and value == minimum):
        raise ValueError(f"{name} must be {'greater than' if strict else 'at least'} {minimum}")
    return float(value)


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def load(path, overrides=()):
    try:
        with open(path, encoding="utf-8") as stream:
            supplied = yaml.safe_load(stream)
    except yaml.YAMLError as error:
        raise ValueError(f"invalid configuration YAML: {error}") from error
    config = _merge(DEFAULTS, supplied)
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"override must be key=value: {override}")
        key, value = override.split("=", 1)
        parts = key.split(".")
        target = config
        for part in parts[:-1]:
            if part not in target or not isinstance(target[part], dict):
                raise ValueError(f"unknown override: {key}")
            target = target[part]
        if parts[-1] not in target or isinstance(target[parts[-1]], dict):
            raise ValueError(f"unknown override: {key}")
        try:
            target[parts[-1]] = yaml.safe_load(value)
        except yaml.YAMLError as error:
            raise ValueError(f"invalid override {key}: {error}") from error
    validate(config)
    return config


def validate(c):
    if c["schema_version"] != 1 or isinstance(c["schema_version"], bool):
        raise ValueError("schema_version must be 1")
    for name in ("input", "output"):
        value = c[name]["snapshot"]
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name}.snapshot is required")
    generator = c["input"]["generator_parameters"]
    if generator is not None and (not isinstance(generator, str) or not generator):
        raise ValueError("input.generator_parameters must be a path")
    if not isinstance(c["output"]["allow_overwrite"], bool):
        raise ValueError("output.allow_overwrite must be boolean")
    geometry = c["geometry"]
    if geometry["type"] not in ("R3", "T3", "PDS", "CYLINDRICAL"):
        raise ValueError("geometry.type must be R3, T3, PDS or CYLINDRICAL")
    if geometry["type"] == "CYLINDRICAL":
        if not generator:
            raise ValueError("CYLINDRICAL requires generator parameters")
        if geometry["period"] is not None:
            geometry["period"] = _number(geometry["period"], "geometry.period")
    elif geometry["period"] is not None:
        raise ValueError("geometry.period applies only to CYLINDRICAL")
    if geometry["type"] == "T3":
        lengths = geometry["box_lengths"]
        if not isinstance(lengths, list) or len(lengths) != 3:
            raise ValueError("T3 requires three geometry.box_lengths")
        geometry["box_lengths"] = [_number(v, "geometry.box_lengths") for v in lengths]
        if geometry["curvature_radius"] is not None:
            raise ValueError("geometry.curvature_radius applies only to PDS")
    else:
        if geometry["box_lengths"] is not None:
            raise ValueError("geometry.box_lengths applies only to T3")
        if geometry["type"] in ("R3", "CYLINDRICAL") and geometry["curvature_radius"] is not None:
            raise ValueError("geometry.curvature_radius applies only to PDS")
        if geometry["curvature_radius"] is not None:
            geometry["curvature_radius"] = _number(geometry["curvature_radius"], "geometry.curvature_radius")
        if geometry["type"] == "R3" and not generator:
            raise ValueError("R3 requires spherical generator parameters")
    for key in ("eta", "support_factor"):
        c["spacing"][key] = _number(c["spacing"][key], f"spacing.{key}")
    interaction = c["interaction"]
    if interaction["kernel"] != "integrated_compact_repulsion" or interaction["mobility"] != "equal":
        raise ValueError("only integrated_compact_repulsion and equal mobility are supported")
    interaction["q_core"] = _number(interaction["q_core"], "interaction.q_core")
    if interaction["q_core"] >= 1:
        raise ValueError("interaction.q_core must be less than 1")
    interaction["core_strength"] = _number(interaction["core_strength"], "interaction.core_strength", strict=False)
    compute = c["compute"]
    if (compute["backend"] != "jax" or compute["precision"] not in ("float32", "float64")
            or compute["device"] not in ("cpu", "gpu")):
        raise ValueError("compute must request JAX CPU or GPU with float32 or float64")
    if compute["device"] == "gpu" and geometry["type"] in ("T3", "CYLINDRICAL"):
        raise ValueError("GPU neighbour search currently supports R3 and PDS only")
    opt = c["optimizer"]
    if opt["method"] != "fire":
        raise ValueError("only FIRE is supported")
    _integer(opt["iterations"], "optimizer.iterations", 1)
    for key in ("max_displacement_fraction", "timestep"):
        opt[key] = _number(opt[key], f"optimizer.{key}")
    if opt["timestep_scale"] not in ("auto", "physical", "min_spacing"):
        raise ValueError("optimizer.timestep_scale must be auto, physical, or min_spacing")
    if opt["timestep_scale"] == "min_spacing" and geometry["type"] != "PDS":
        raise ValueError("optimizer.timestep_scale min_spacing is supported only for PDS")
    search = c["neighbor_search"]
    expected_backend = "gpu_cell" if compute["device"] == "gpu" else "spacing_binned_ckdtree"
    if search["backend"] == "auto":
        search["backend"] = expected_backend
    if search["backend"] != expected_backend:
        raise ValueError(f"{compute['device']} requires neighbor_search.backend: "
                         f"{expected_backend} or auto")
    search["skin"] = _number(search["skin"], "neighbor_search.skin")
    _integer(search["max_pairs"], "neighbor_search.max_pairs")
    if isinstance(search["workers"], bool) or not isinstance(search["workers"], int) or (
            search["workers"] < 1 and search["workers"] != -1):
        raise ValueError("neighbor_search.workers must be -1 or a positive integer")
    for key in ("max_temp_bytes", "initial_occupancy", "initial_pair_capacity"):
        _integer(search[key], f"neighbor_search.{key}", 1)
    radial = c["radial_profile"]
    if radial["constraint"] not in ("auto", "shell", "none", "fixed_radius"):
        raise ValueError("radial_profile.constraint must be auto, shell, fixed_radius, or none")
    if radial["constraint"] == "fixed_radius" and geometry["type"] != "PDS":
        raise ValueError("radial_profile.constraint fixed_radius is supported only for PDS zoom")
    _integer(radial["minimum_particles_per_bin"], "radial_profile.minimum_particles_per_bin", 1)
    for key in ("median_absolute_resolution_error", "percentile_95_resolution_error",
                "maximum_enclosed_mass_error", "maximum_species_fraction_change"):
        radial[key] = _number(radial[key], f"radial_profile.{key}", strict=False)
    _integer(c["random"]["seed"], "random.seed")
    if c["random"]["deterministic"] is not True:
        raise ValueError("only deterministic preprocessing is supported")
    checkpoint = c["checkpoint"]
    if not isinstance(checkpoint["enabled"], bool):
        raise ValueError("checkpoint.enabled must be boolean")
    _integer(checkpoint["interval_iterations"], "checkpoint.interval_iterations", 1)
    if checkpoint["enabled"] and (not isinstance(checkpoint["path"], str) or not checkpoint["path"]):
        raise ValueError("checkpoint.path is required when checkpointing is enabled")
    validation = c["validation"]
    validation["close_pair_q_threshold"] = _number(validation["close_pair_q_threshold"],
                                                    "validation.close_pair_q_threshold")
    if validation["close_pair_q_threshold"] > 1:
        raise ValueError("validation.close_pair_q_threshold must not exceed 1")
    validation["required_close_pair_reduction"] = _number(
        validation["required_close_pair_reduction"], "validation.required_close_pair_reduction", strict=False)
    if validation["required_close_pair_reduction"] > 1:
        raise ValueError("validation.required_close_pair_reduction must not exceed 1")
    if Path(c["input"]["snapshot"]).suffix not in (".dat", ".hdf5"):
        raise ValueError("input.snapshot must be .dat or .hdf5")
