# StePS

**STEreographically Projected cosmological Simulations**

StePS is a C++ cosmological N-body code for dark-matter-only simulations in $\mathbb{R}^3$, $S^1 \times \mathbb{R}^2$, $\mathbb{T}^3$, and Poincare dodecahedral space ($S^3/I^*$). It supports direct summation and Barnes-Hut octree solvers on CPUs and NVIDIA GPUs.

## Authors and Contributors

### Primary author

**Gábor Rácz**<br>
Department of Physics, University of Helsinki<br>
Jet Propulsion Laboratory, California Institute of Technology<br>
Department of Physics of Complex Systems, Eötvös Loránd University<br>
Department of Physics & Astronomy, Johns Hopkins University

### Contributors

**Viola Varga**<br>
Department of Physics, University of Helsinki

**Balázs Pál**<br>
Department of Physics of Complex Systems, Eötvös Loránd University<br>
Institute for Particle and Nuclear Physics, HUN-REN Wigner Research Centre for Physics

## Main features
- Optimized to run dark matter only N-body simulations in ΛCDM, wCDM or CPL (w0waCDM) cosmologies.
- Running simulations with other expansion rates are possible by using external tabulated expansion histories.
- Able to run standard periodic ($\mathbb{T}^3$), cylindrical ($S^1 \times \mathbb{R}^2$), and non-periodic spherical ($\mathbb{R}^3$) cosmological simulations.
- Direct, Octree (a.k.a. Barnes-Hut), and randomized Octree force calculation on CPU and GPU.
- Can be used to make periodic, quasi-periodic, cylindrical or spherical glass.
- Available for GNU/Linux and Darwin (macOS).
- Written in C++ with MPI, OpenMP and CUDA parallelization.
- Able to use multiple GPUs simultaneously in a large computing cluster.
- Supported Initial Condition formats are HDF5, Gadget2, and ASCII.
- Supported output formats are ASCII and HDF5.

The StePS initial condition generator is maintained separately at [`eltevo/stepsic`](https://github.com/eltevo/stepsic).

## Repository Layout

All commands in this document assume you are in the StePS source directory:

```bash
cd StePS/StePS
```

Important files and directories:

| Path | Purpose |
| --- | --- |
| `src/` | C++ and CUDA source files |
| `examples/` | Example parameter files and bundled initial conditions |
| `Template-LinuxGCC-Makefile` | GNU/Linux template for GCC or conda GCC |
| `Template-LinuxICC-Makefile` | GNU/Linux template for Intel compilers |
| `Template-Darwin-Makefile` | macOS template for LLVM/Clang |
| `environment.yml` | Conda environment for the recommended Linux build |
| `build.sh` | Convenience conda build script; defaults to a CPU build and forwards make variables such as `USING_CUDA=YES` |
| `CHANGELOG.md` | Version history |

## Requirements

Required:

- C++17 compiler: GCC, Intel `icpc`/`icpx`, or Clang
- MPI implementation: OpenMPI is recommended
- OpenMP support
- `make`

Optional:

- HDF5 for HDF5 input/output. The templates enable it by default with `-DHAVE_HDF5`.
- NVIDIA CUDA Toolkit for GPU acceleration. CUDA builds are supported on GNU/Linux only.

Combine `USING_CUDA = YES` with `-DUSE_BH` to use the GPU Barnes-Hut solver.

## Installation

### Get the Source

```bash
git clone https://github.com/eltevo/StePS.git
cd StePS/StePS
```

### Recommended Linux Build with Conda

The conda environment provides a consistent GCC toolchain, OpenMPI, HDF5, and build utilities. It does not install CUDA; for GPU builds, install the CUDA Toolkit system-wide first.

```bash
conda env create -f environment.yml
conda activate steps
cp Template-LinuxGCC-Makefile Makefile
./build.sh
```

With no extra arguments, `build.sh` runs a clean build with the conda compiler, MPI, and HDF5 paths and produces the CPU executable:

```text
build/StePS
```

Any additional arguments are forwarded to `make`. For a GPU build, pass `USING_CUDA=YES`. The Makefile defaults `CUDA_PATH` to `/usr/local/cuda`; override it with `CUDA_PATH=...` if the CUDA Toolkit is installed elsewhere:

```bash
./build.sh USING_CUDA=YES
./build.sh USING_CUDA=YES CUDA_PATH=/opt/cuda
```

This produces the CUDA executable:

```text
build/StePS_CUDA
```

Before running `./build.sh`, edit `Makefile` if you need a different topology, precision, force solver, or compile-time cosmology option.

### Manual Linux Build

Install a compiler, MPI, OpenMP, and optionally HDF5/CUDA through your system or cluster environment. Then copy the closest template and edit paths in `Makefile`:

```bash
cp Template-LinuxGCC-Makefile Makefile
```

Set these variables as needed:

```make
CXX       = g++
MPI_INC   = -I/path/to/mpi/include
MPI_LIBS  = -L/path/to/mpi/lib -lmpi
HDF5_INC  = -I/path/to/hdf5/include
HDF5_LIBS = -L/path/to/hdf5/lib -lhdf5
CUDA_PATH = /path/to/cuda
```

Build:

```bash
make -j
```

For CUDA, enable the build mode (`CUDA_PATH` above must point at the CUDA Toolkit):

```make
USING_CUDA = YES
```

Then rebuild:

```bash
make clean
make -j
```

### Intel Compiler Build

For Intel compiler environments, start from the Intel template:

```bash
cp Template-LinuxICC-Makefile Makefile
```

Set these variables to match your installed Intel, MPI, HDF5, and CUDA modules:

```make
CXX       = icpx          # or icpc
MPI_INC   = -I/path/to/intel/mpi/include
MPI_LIBS  = -L/path/to/intel/mpi/lib -lmpi
HDF5_INC  = -I/path/to/hdf5/include
HDF5_LIBS = -L/path/to/hdf5/lib -lhdf5
CUDA_PATH = /path/to/cuda
```

Build:

```bash
make -j
```

### macOS Build

CUDA is not supported by the macOS template. Install LLVM/Clang, OpenMPI, libomp, and HDF5, then start from:

```bash
cp Template-Darwin-Makefile Makefile
```

Set these variables to your Homebrew or local installation paths:

```make
CXX       = /path/to/llvm/bin/clang
MPI_INC   = -I/path/to/mpi/include
MPI_LIBS  = -L/path/to/mpi/lib -lmpi
OMP_INC   = -I/path/to/libomp/include
OMP_LIBS  = -L/path/to/libomp/lib
HDF5_INC  = -I/path/to/hdf5/include
HDF5_LIBS = -L/path/to/hdf5/lib -lhdf5
```

Build:

```bash
make -j
```

## Compile-Time Configuration

StePS uses compile-time options to produce an executable optimized for one simulation family. Edit the top of `Makefile` before building.

### Core Build Options

| Option | Description |
| --- | --- |
| `USING_CUDA = YES` | Builds `build/StePS_CUDA` with CUDA force kernels. Linux only. |
| `USING_CUDA = NO` | Builds the CPU executable `build/StePS`. |
| `OPT += -DUSE_SINGLE_PRECISION` | Uses 32-bit precision in force calculation. Faster and lower-memory, especially on GPUs. |
| `OPT += -DHAVE_HDF5` | Enables HDF5 input and output. Required for `OUTPUT_FORMAT 2`. |
| `OPT += -DGLASS_MAKING` | Enables glass-making mode with reversed gravity. |
| `OPT += -DSAVE_ACCELERATIONS` | Saves calculated accelerations to HDF5 snapshots. Requires HDF5 output. |

### Force Solvers

| Option | Description |
| --- | --- |
| No force-solver flag | Direct summation. |
| `OPT += -DUSE_BH=0.25` | CPU or CUDA Barnes-Hut octree solver with opening angle `theta = 0.25`. |
| `OPT += -DRANDOMIZE_BH=123456` | Randomizes Barnes-Hut domains using the given seed. Recommended with Barnes-Hut. |

The CUDA solver builds the tree on the host and traverses it on the GPUs.
To compare it with the CPU solver on a CUDA-capable machine, run
`CUDA_PATH=/path/to/cuda sh tests/run_cuda_bh_compare.sh` from the `StePS` directory.

### Force Softening
| Option | Description |
| --- | --- |
| No force-softening flag | Cubic-spline softening (Monaghan & Lattanzio, 1985). |
| `OPT += -DGRAVITYSOFTENINGC2` | C2-Wendland softening (Wendland, 1995). |

### Boundary Conditions and Topology

| Option | Description |
| --- | --- |
| No boundary flag | Non-periodic `R^3` topology. |
| `OPT += -DPERIODIC` | Fully periodic `T^3` topology. |
| `OPT += -DPOINCARE_DODECAHEDRAL` | Poincare Dodecahedral Space topology (`S^3/I*` where I* is the binary icosahedral group). |
| `OPT += -DPERIODIC_Z` | Cylindrical `S^1 x R^2` topology with periodic `z`. |
| `OPT += -DPERIODIC_Z_RSPACELOOKUP` | Builds the cylindrical lookup table by direct real-space summation. Requires `-DPERIODIC_Z`. |
| `OPT += -DPERIODIC_Z_NOLOOKUP` | Uses direct real-space summation of periodic images for every cylindrical interaction. Requires `-DPERIODIC_Z`. |
| `EWALD_INTERPOLATION_ORDER = 0` | NGP interpolation for Ewald lookup tables. |
| `EWALD_INTERPOLATION_ORDER = 2` | CIC interpolation for Ewald lookup tables. |
| `EWALD_INTERPOLATION_ORDER = 4` | TSC interpolation for Ewald lookup tables. |

Use only one of `-DPERIODIC`, `-DPOINCARE_DODECAHEDRAL`,  and `-DPERIODIC_Z`.

The compile-time boundary flag and the parameter-file `IS_PERIODIC` setting must match. If they contradict each other, StePS exits with an error.

### Cosmology Options

Set the background cosmology at compile time:

| Option | Description |
| --- | --- |
| `OPT += -DCOSMOPARAM=0` | Standard ΛCDM. |
| `OPT += -DCOSMOPARAM=1` | wCDM with constant dark-energy equation of state `w0`. |
| `OPT += -DCOSMOPARAM=2` | w0waCDM, also known as CPL. |
| `OPT += -DCOSMOPARAM=-1` | Read tabulated expansion history from an ASCII file. |

## Running Simulations

Run StePS from the source directory so relative paths in the example parameter files resolve correctly.

The output directory specified by `OUT_DIR` must already exist. StePS checks this at startup and exits if the directory is missing.

### CPU Executable

Use `OMP_NUM_THREADS` to set OpenMP threads per MPI task:

```bash
export OMP_NUM_THREADS=8
mpirun -np 1 ./build/StePS ./examples/LCDM_SP_1860_com_VOI100.param
```

The CPU executable also accepts an optional third argument that sets the OpenMP thread count:

```bash
mpirun -np 1 ./build/StePS ./examples/LCDM_SP_1860_com_VOI100.param 8
```

On some MPI installations, process binding can slow down hybrid MPI/OpenMP runs. Disable binding when needed:

```bash
mpirun -np 4 --bind-to none ./build/StePS ./examples/LCDM_SP_1860_com_VOI100.param
```

### CUDA Executable

For CUDA builds, the optional third argument is the number of GPUs per MPI task. If omitted, StePS uses one GPU per MPI task.

```bash
export OMP_NUM_THREADS=1
mpirun -np 1 ./build/StePS_CUDA ./examples/LCDM_SP_1860_com_VOI100.param 1
```

For multiple GPUs per task, set both the OpenMP thread count and the GPU count to the number of GPUs assigned to that task:

```bash
export OMP_NUM_THREADS=2
mpirun -np 1 ./build/StePS_CUDA ./examples/LCDM_SP_1860_com_VOI100.param 2
```

On clusters, launch the MPI process count, OpenMP thread count, and GPU count to match the resources allocated by the scheduler.

## Example Workflows

### Included Spherical LambdaCDM Example

The repository includes a compactified `R^3` ΛCDM example with an HDF5 initial condition:

```text
examples/LCDM_SP_1860_com_VOI100.param
examples/ic/IC_LCDM_SP_1860Mpc_Nr224_Nhp32_ds105_z63_VOI100.hdf5
```

Create the output directory:

```bash
mkdir -p ./examples/LCDM_SP_1860_com_VOI100
```

Run on one GPU:

```bash
export OMP_NUM_THREADS=1
mpirun -np 1 ./build/StePS_CUDA ./examples/LCDM_SP_1860_com_VOI100.param 1
```

Run on CPU:

```bash
export OMP_NUM_THREADS=8
mpirun -np 1 ./build/StePS ./examples/LCDM_SP_1860_com_VOI100.param
```

This example contains about 1.8 million particles, so GPU acceleration is recommended when available.

### Non-Comoving LambdaCDM Example

The non-comoving example uses the same bundled initial condition family:

```text
examples/LCDM_SP_1860_noncom_VOI100.param
```

For non-comoving cosmological runs, `a_max` is interpreted as the final physical time in Gyr. StePS prints a warning if `a_max` is left at `1.0`, because that is often intended as a final scale factor in comoving runs.

### Cylindrical Examples

The cylindrical `S^1 x R^2` parameter files are:

```text
examples/LCDM_cylindrical_Lz100_D1000.param
examples/LCDM_cylindrical_Lz500_D1000.param
```

Use them with an executable built with:

```make
OPT += -DPERIODIC_Z
```

These parameter files reference cylindrical initial conditions and, for Barnes-Hut correction, glass files that are not bundled with this source tree. Generate or provide matching files before running them. The StePS initial condition generator is available at [`eltevo/stepsic`](https://github.com/eltevo/stepsic).

## Parameter Files

Parameter files are plain text files with one keyword and one value per line. Lines in the example files are grouped for readability, but StePS scans by keyword.

### Cosmological Parameters

| Parameter | Meaning |
| --- | --- |
| `Omega_b` | Baryon density parameter. |
| `Omega_lambda` | Dark-energy density parameter. |
| `Omega_m` | Matter density parameter. |
| `Omega_r` | Radiation density parameter. |
| `HubbleConstant` | Hubble constant in `km/s/Mpc`. |
| `a_start` | Initial scale factor for cosmological runs. |
| `a_max` | Final scale factor for comoving runs, or final physical time in Gyr for non-comoving runs. |

### Simulation Parameters

| Parameter | Meaning |
| --- | --- |
| `COSMOLOGY` | `1` for cosmological simulations, `0` for traditional N-body simulations. |
| `IS_PERIODIC` | Boundary behavior. `0` = open boundaries, `1` = nearest images, `2` or larger = Ewald/high-precision periodic forces where supported. |
| `COMOVING_INTEGRATION` | `1` for comoving integration, `0` for physical-coordinate integration. |
| `L_BOX` | Periodic box length in `T^3` or periodic height in `S^1 x R^2`. |
| `R_SIM` | Simulation radius for `R^3` or cylindrical `S^1 x R^2` runs. |
| `PDS_R_CURV` | Positive curvature radius of S^3 for Poincare dodecahedral space. |
| `IC_FILE` | initial condition file path. Relative paths are resolved from the run directory. |
| `IC_FORMAT` | `0` = ASCII, `1` = Gadget2 binary, `2` = Gadget-HDF5/HDF5. |
| `OUT_DIR` | Output directory. It must exist before startup. |
| `OUT_LST` | Optional output time/redshift list. If unavailable, StePS uses `FIRST_T_OUT` and `H_OUT`. |
| `OUTPUT_TIME_VARIABLE` | `0` = physical time in Gyr, `1` = redshift. |
| `OUTPUT_FORMAT` | `0` = ASCII, `2` = HDF5. HDF5 requires `-DHAVE_HDF5`. |
| `REDSHIFT_CONE` | `0` = normal snapshots, `1` = redshift cone output. |
| `MIN_REDSHIFT` | Minimum redshift used in redshift-cone simulations. |
| `ACC_PARAM` | Timestep accuracy parameter. Smaller values are more accurate and slower. |
| `STEP_MIN` | Minimum timestep in Gyr. |
| `STEP_MAX` | Maximum timestep in Gyr. |
| `PARTICLE_RADII` | Softening length of the minimum-mass particle. Comoving units when `COMOVING_INTEGRATION = 1`, physical units otherwise. |
| `FIRST_T_OUT` | First output time or redshift, depending on `OUTPUT_TIME_VARIABLE`. |
| `H_OUT` | Output spacing in time or redshift, depending on `OUTPUT_TIME_VARIABLE`. |
| `SNAPSHOT_START_NUMBER` | Initial snapshot number for restart or continuation workflows. |
| `RESTART` | `0` (default) starts normally; `1` resumes from the latest snapshot in `OUT_DIR`. Other values are errors. |
| `H_INDEPENDENT_UNITS` | `0` = Mpc/Msol-style units, `1` = Mpc/h and Msol/h-style units. |
| `TIME_LIMIT_IN_MIN` | Wall-clock time limit in minutes. `0` or omitted disables the limit. |

### Geometry and length units

| Topology | Geometry parameters used |
| --- | --- |
| `R^3` | `R_SIM` sets the simulation radius used for density and radial corrections. |
| `T^3` | `L_BOX` sets the periodic box length. |
| `S^1 x R^2` | `L_BOX` sets the periodic height and `R_SIM` the cylindrical radius. |
| PDS (`S^3/I*`) | `PDS_R_CURV` sets the curvature radius. `L_BOX` and `R_SIM` do not set the PDS geometry or Barnes-Hut tree size; they can still appear in output metadata. |

For cosmological runs, `H_INDEPENDENT_UNITS 1` specifies `L_BOX`, `R_SIM`,
`PDS_R_CURV`, particle positions, softening and redshift-cone radial limits in
Mpc/h, and particle masses in 10^11 Msol/h. StePS converts them to internal
Mpc and 10^11 Msol using `h = HubbleConstant / 100`. Snapshot and cone lengths
and masses are written in the corresponding input units; velocities remain in
km/s. Forces, including HDF5 `Accelerations` and radial BH correction values,
are always saved in internal units. With
`H_INDEPENDENT_UNITS 0`, lengths and masses use Mpc and 10^11 Msol. For PDS parameter files previously
run with Hubble-independent units, multiply an old Mpc `PDS_R_CURV` value by
`h` to preserve the same physical curvature radius. Likewise, old `R_SIM`
values given in Mpc must be multiplied by `h`. The T^3 Ewald HDF5 lookup table
is an internal computational cache and always uses internal Mpc.
Gadget binary ICs use Mpc/h positions and 10^10 Msol/h masses. Their header's
`HubbleParam` is used to convert these to internal units regardless of
`H_INDEPENDENT_UNITS`. In T^3 cosmological runs, equal particle masses are
instead determined from the cosmological density and box volume.

The internal force array `F` has units 10^11 Msol/Mpc² and excludes the
gravitational constant. Multiplication by G gives an acceleration unit of
Mpc/(47.14829951063323 Gyr)^2, approximately 1.394 × 10^-14 m/s^2. HDF5
`Accelerations` stores `F`, not the complete acceleration including the
cosmological scale-factor and Hubble-drag terms.

### Cylindrical Force Table Parameters

These parameters are used by `S^1 x R^2` builds:

| Parameter | Meaning |
| --- | --- |
| `RADIAL_FORCE_ACCURACY` | Integration resolution for radial force lookup-table calculation. |
| `RADIAL_FORCE_TABLE_SIZE` | Number of radial lookup-table samples. |

### Barnes-Hut Parameters

These parameters are used only when the executable is built with `-DUSE_BH`:

| Parameter | Meaning |
| --- | --- |
| `RADIAL_BH_FORCE_CORRECTION` | `0` disables radial correction, `1` enables it for Non-periodic (`R^3`) and cylindrical (`S^1 x R^2`) runs. Ignored for fully periodic `T^3` and Poincare Dodecahedral Space manifolds. |
| `GLASS_FILE_FOR_BH_FORCE_CORRECTION` | Glass file used to estimate the correction. Use `None` to use the IC file. |
| `RADIAL_BH_FORCE_TABLE_SIZE` | Lookup-table size for radial BH force correction. |
| `RADIAL_BH_FORCE_TABLE_ITERATION` | Iteration count for randomized BH correction table calculation. |

When radial correction is enabled, StePS saves `radial_bh_force_table.dat` in
the output directory and reuses it on restart if its metadata  match the current
run. Incompatible, malformed and older tables without metadata are regenerated
and overwritten.

### Alternative Cosmology Parameters

These are active only when the matching `COSMOPARAM` value is compiled in:

| Compile option | Parameter | Meaning |
| --- | --- | --- |
| `-DCOSMOPARAM=1` | `w0` | Constant dark-energy equation of state. |
| `-DCOSMOPARAM=2` | `w0` | Dark-energy equation of state at `z = 0`. |
| `-DCOSMOPARAM=2` | `wa` | CPL evolution parameter. |
| `-DCOSMOPARAM=-1` | `EXPANSION_FILE` | ASCII file with columns `t [Gyr]`, `a(t)`, `H(t) [km/s/Mpc]`. |
| `-DCOSMOPARAM=-1` | `INTERPOLATION_ORDER` | Interpolation order for tabulated histories. Supported values: `1`, `2`, `3`. |

## Output Files

### Snapshot Output

If `OUTPUT_FORMAT = 2` and HDF5 support is enabled, StePS writes HDF5 snapshots. The HDF5 header includes simulation metadata such as cosmology, geometry, version, compiler, build date, git branch, and git commit.

If `OUTPUT_FORMAT = 0`, particle snapshots are written as ASCII files:

```text
z*.dat, t*.dat:
x[Mpc]  y[Mpc]  z[Mpc]  v_x[km/s]  v_y[km/s]  v_z[km/s]  M[1e11 M_sol]
```

ASCII snapshots start with a `# StePS snapshot:` metadata line containing the
internal time, scale factor, cone particle count, and particle count. StePS can
read these snapshots as initial conditions; external readers must skip the
comment line.

### Restarting

Set `RESTART 1` and leave `OUT_DIR` and `OUTPUT_FORMAT` pointing to the existing
run. StePS chooses the highest numbered HDF5 snapshot or the ASCII snapshot
with the latest saved simulation time, and uses its state instead of `IC_FILE`,
`IC_FORMAT`, `a_start`, and `SNAPSHOT_START_NUMBER`. HDF5 restart reads the
scale factor or time from the snapshot header, keep the simulation's cosmology,
integration mode, units, topology, and output schedule consistent with the
 checkpoint. ASCII restart requires the metadata header described above. Existing
snapshots are not overwritten. Increase `a_max` if the checkpoint has already
reached the former end of the run.

Timestep numbering resumes from the number of data rows through the first
matching checkpoint in `Logfile.dat`. The logfile remains append-only, so
repeated or branched histories can make that count differ from the original
run's timestep. If the logfile is missing, invalid, or has no matching row,
StePS warns and starts numbering at zero.

For R^3 redshift-cone runs, the snapshot records the number of cone entries
already written. Restart restores the saved particle IDs and removes later
cone entries before continuing. HDF5 cone files record their valid entry count
in `/Header/StePS_ValidCount`; the datasets remain allocated for all particles.

Important note: Restart restores snapshot state, not the original adaptive timestep
or random-number generator state, so it is not a bitwise continuation.

Redshift-cone ASCII output:

```text
redshift_cone.dat:
x[Mpc]  y[Mpc]  z[Mpc]  v_x[km/s]  v_y[km/s]  v_z[km/s]  M[1e11 M_sol]  R[Mpc]  z  particle_ID
```
Lengths and masses use Mpc/h and 10^11 Msol/h when `H_INDEPENDENT_UNITS` is 1.

### Log Files

Standard simulation log:

```text
Logfile.dat:
1. Time [Gyr]
2. Max_Error [internal units]
3. Step_Size [Gyr]
4. Scale factor
5. Redshift
6. Hubble_Parameter [km/s/Mpc]
7. Deceleration_Parameter
8. Omega_m
```

Glass-making log:

```text
Glass_logfile.dat:
1. Cosmic time [Gyr]
2. Scale factor (a/a_start)
3. Redshift
4. Hubble_Parameter [km/s/Mpc]
5. Deceleration_Parameter
6. Mean(F) [internal units]
7. Max(F) [internal units]
8. Mean(A) [internal units]
9. Max(A) [internal units]
10. Mean(disp) [Mpc]
11. Max(disp) [Mpc]
12. Mean(velocity) [km/s]
13. Max(velocity) [km/s]
```

## Troubleshooting

| Symptom | Check |
| --- | --- |
| `Missing parameter file!` | Pass a parameter file as the first executable argument. |
| `output directory does not exist` | Create the directory named by `OUT_DIR` before running. |
| HDF5 output falls back or fails | Build with `OPT += -DHAVE_HDF5` and verify `HDF5_INC`/`HDF5_LIBS`. |
| CUDA build cannot find `nvcc` | Set `CUDA_PATH` to the CUDA Toolkit installation. |
| Boundary-condition startup error | Rebuild with the compile-time topology matching `IS_PERIODIC`. |
| Hybrid MPI/OpenMP run is unexpectedly slow | Try `mpirun --bind-to none ...` and verify thread/process placement. |

## Citation

If you publish academic work using StePS or StePS-generated data, please cite the relevant papers listed in the repository-level [`README.md`](../README.md#steps---stereographically-projected-cosmological-simulations).

If you use the separate initial condition generator, please also cite the `stepsic` paper referenced by the root README.

## Acknowledgement

The development of this code has been supported by the Department of Physics of Complex Systems, ELTE. GR thanks the Department of Physics & Astronomy, Johns Hopkins University, for supporting this work. GR acknowledges sponsorship of a NASA Postdoctoral Program Fellowship and support from JPL, which is run under contract by California Institute of Technology for NASA. The developer acknowledges support from NSF award 1616974. GR acknowledges the support of the Research Council of Finland grant 354905 and the European Research Council via ERC Consolidator grant KETJU, no. 818930.