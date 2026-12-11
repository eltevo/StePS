# Geometric relaxation before StePS glass making

`RelaxZoomInitialLoad.py` is an experimental short-range geometric
pre-relaxer. It reduces close particle pairs; it does not replace the StePS
N-body glass-making run or establish glass quality by itself.

## Requirements and supported geometries

Run from `tools/GenerateIC_for_3DSphericalGlassMaking`, so the relative paths
in the examples resolve correctly. The Python environment needs NumPy, SciPy,
PyYAML, h5py, Astropy, pynverse and JAX. The local `astropy-env` environment
has been used for CPU runs; GPU runs need a working CUDA-enabled JAX environment
(the local tests used `astropy-gpu-env`).

| `geometry.type` | Load | CPU | GPU |
| --- | --- | --- | --- |
| `R3` | spherical zoom | yes | experimental |
| `CYLINDRICAL` | cylindrical zoom; z periodic | yes | no |
| `PDS` | homogeneous or zoom, S^3/I* | yes | experimental |
| `T3` | homogeneous periodic box | yes | no |

Both `float32` and `float64` arithmetic are available on supported paths.
CPU preprocessing and final diagnostics also run during GPU jobs. PDS zoom
and very large particle counts remain experimental; performance and memory
requirements must be checked for each load.

## Quick start

First generate a snapshot using the matching generator and YAML; see the
[spherical/cylindrical guide](GenerateIC_for_3DSphericalGlassMaking.md) and
[PDS guide](GenerateIC_for_PDSGlassMaking.md). Inspect the matching relaxation
example before running it:

```bash
cd tools/GenerateIC_for_3DSphericalGlassMaking
conda run -n astropy-env python RelaxZoomInitialLoad.py \
  --config yamlfiles/RelaxIC_Cylindrical_Lz100_R500_Nz200_Nr300.yaml --dry-run
conda run -n astropy-env python RelaxZoomInitialLoad.py \
  --config yamlfiles/RelaxIC_Cylindrical_Lz100_R500_Nz200_Nr300.yaml
```

`--dry-run` loads and validates the input and configuration and prints a rough
neighbour estimate; it does not relax or write the output. It still checks
output and checkpoint paths. Use a new output and checkpoint path for each
run; existing output is rejected by default.

For the [500k homogeneous PDS example](../yamlfiles/RelaxIC_PDS_N500k.yaml),
set paths to match your data and use a CUDA-enabled environment:

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false conda run -n astropy-gpu-env \
  python RelaxZoomInitialLoad.py --config yamlfiles/RelaxIC_PDS_N500k.yaml
```

The script prints the resolved settings, stages and timings. Override settings
without editing the YAML using repeatable `--set section.key=value`, for
example `--set compute.device=gpu --set compute.precision=float32`. Leave
`neighbor_search.backend: auto` to select the correct backend when switching
devices. Unsupported combinations fail explicitly.

## Configuration essentials

* `input.snapshot`: a single `.hdf5` snapshot or seven-column `.dat` file
  (`x y z vx vy vz mass`). Output must have the same format.
* `input.generator_parameters`: the matching generator YAML. Required for R3
  and cylindrical zoom profiles, and for PDS zoom. PDS homogeneous HDF5 can
  instead supply its curvature radius in the header or in
  `geometry.curvature_radius`; `.dat` has no header.
* `output.snapshot`: new output filename. HDF5 output copies the input and
  replaces only coordinates; masses, velocities, IDs, header and other data
  are preserved. ASCII IDs are implicit row indices. Set
  `output.allow_overwrite: true` only deliberately.
* For T3 set `geometry.box_lengths: [Lx, Ly, Lz]` and use equal masses.
  For CYLINDRICAL, `geometry.period` must agree with the generator's `LZSIM`
  and the StePS solver's period. The x and y directions are nonperiodic.
* `optimizer.iterations` controls the requested FIRE steps; monitor the
  close-pair and radial diagnostics rather than assuming a fixed count is
  sufficient. `optimizer.timestep_scale: auto` scales PDS zoom timesteps by
  minimum local spacing but retains physical timesteps for homogeneous PDS.
  `min_spacing` is an experimental PDS alternative; it changes the trajectory
  and can increase rebuild frequency.
* `neighbor_search.workers` sets CPU search parallelism (`-1` requests all
  available CPUs). `max_pairs` and `max_temp_bytes` are limits, not guarantees
  of peak GPU memory. Overflow fails explicitly rather than truncating pairs.
  On homogeneous PDS GPU runs a positive `skin` allows reuse of a checked
  neighbour list. A larger skin can reduce rebuilds but uses more pair storage
  and can exceed memory or pair limits.
* `radial_profile.constraint: auto` selects shell confinement for R3 and
  cylindrical zoom, fixed initial zoom radii for PDS zoom, and no constraint
  for homogeneous loads. `shell` can create substantial artificial pileup at
  shell boundaries; `fixed_radius` suppresses radial movement. `none` allows
  profile migration and may fail validation. These are experimental tradeoffs,
  not interchangeable scientific guarantees.

On one 500,000-particle homogeneous PDS input, a previous 100-step GPU run
reduced close pairs from 95,590 to 38. A later shared-GPU test of the optimized
code measured a reused-list step at about 0.53 s versus 3.30 s using all 120
images; the first list build took 104 s. These measurements do not establish
full-run speed or convergence of the new code, and will vary with the hardware
and other GPU work.

For an interrupted run, provide the matching checkpoint using
`--resume path/to/checkpoint.hdf5` and keep the input and physics settings
compatible. Increase `optimizer.iterations` to continue further and select a
new output path if the old one exists. Source-code changes can invalidate
checkpoints; start with a fresh checkpoint after updating the code.

## Results and limitations

The snapshot is accompanied by `.history.csv`, `.resolved.yaml`, and
`.validation.json`; zoom runs also produce `.mass_resolution.csv`. Validation
checks the configured close-pair reduction, coincidences, domain, and applicable
radial-profile and constraint conditions. Exit codes: `0` success, `1`
configuration/input error, `2` numerical failure, `3` failed validation, and
`4` incompatible or invalid checkpoint.

Zoom validation also reports the fraction of particles within 2% of a shell
edge before and after relaxation. It warns if that fraction increases by more
than five percentage points and more than doubles. This heuristic is a
diagnostic, **not** a pass/fail criterion. An independent analysis of existing
shell-constrained outputs found:

| Existing example | Iterations | Close pairs before / after | Shell-edge fraction before / after |
| --- | ---: | ---: | ---: |
| R3, 1,798,866 particles, GPU | 300 | 342,869 / 1,782 | 4.3% / 29.3% |
| Cylindrical, 44,854 particles, CPU | 350 | 8,816 / 797 | 3.9% / 49.5% |

Both outputs passed their original checks, and particle masses, velocities and
IDs were unchanged, but the edge accumulation is substantial. Inspect shell
structure, isotropy and downstream StePS glass quality independently. A
passing close-pair or radial-mass check alone does not establish an unbiased
glass.

A 100-step cylindrical trial with `constraint: none` kept the edge fraction
near 4%, but failed the close-pair, domain and radial-profile checks: one
particle left the domain and 82 previously valid radial bins became too sparse.
It is therefore not a validated substitute for shell confinement.

For deployment, include the `steps_relaxation/` package with the entry script
and preserve the repository's `tools/Utils/` layout; the script imports shared
I/O, compactification and PDS utilities. It is not a standalone single-file
program.
