# Poincare Dodecahedral Space (PDS) Topology in StePS

## Overview

StePS v3.0.0.0 introduces support for **Poincare Dodecahedral Space** (PDS)
as a fourth topology option alongside $\mathbb{R}^3$, $T^3$, and $S^1 \times \mathbb{R}^2$. PDS is
the quotient manifold $S^3/I^*$ -- a compact,
positively curved 3-manifold constructed by identifying opposite faces of a spherical dodecahedron
with a $\pi/5$ ($36^\circ$) twist. The isometry group $I^*$ is the **binary icosahedral group**, which has 120 elements.

PDS has historically been proposed as a candidate topology for the observable
Universe ([Luminet et al. 2003](https://scixplorer.org/abs/2003Natur.425..593L/abstract),
*Nature* 425, 593). An optimal fit to the WMAP3 data gave
$\Omega_{\mathrm{tot}}=1.018$ ([Caillerie et al. 2007](https://scixplorer.org/abs/2007A%26A...476..691C/abstract)).
For the reference value $H_0=67.66 \mathrm{km s^{-1} Mpc^{-1}}$, this implies the curvature radius and injectivity diameter

$$
R_{\mathrm{curv}}=
\frac{c}{H_0\sqrt{\Omega_{\mathrm{tot}}-1}}
\simeq33.0 \mathrm{Gpc},
\qquad
2r_{\mathrm{inj}}=
\frac{\pi}{5}R_{\mathrm{curv}}
\simeq20.8 \mathrm{Gpc}.
$$

Here, the characteristic cell size means $2r_{\mathrm{inj}}$, twice the
injectivity radius, following
[Roukema and Kazimierczak (2011)](https://scixplorer.org/abs/2011A%26A...533A..11R/abstract).
Additional PDS parameter estimates are discussed by
[Roukema et al. (2008)](https://scixplorer.org/abs/2008A%26A...492..657R/abstract).
Running N-body simulations in PDS topology
allows direct tests of this hypothesis by computing the non-linear structure formation in the correct
background geometry.

---

## Physics

### Geometry of $S^3/I^*$

Particles live on the 3-sphere $S^3 \subset \mathbb{R}^4$. Their positions are
stored as unit quaternions $q=(q_0,q_1,q_2,q_3)$ in the separate array
`PDS_Q[4*N]`.

The binary icosahedral group $I^*$ has 120 elements. Each particle in
the **fundamental domain** of $S^3/I^*$ has 119 image copies at other locations
on $S^3$, making $I^*$ analogous to the translation-image lattice in $T^3$.

The **fundamental domain** is the Voronoi cell of the identity element
$e_0=(1,0,0,0)$:

$$
q\in\mathcal D
\quad\Longleftrightarrow\quad
q_0=\max_{g\in I^*}(q\cdot g).
$$
Boundary wrapping is equivalent to finding the nearest domain centre and left-multiplying by its
conjugate.

### Force law

The gravitational force on $S^3$ uses the **background-compensated kernel**
(per unit source mass, with curvature radius $R$):

$$
|F| = \frac{GM\left[1 - V(\chi)/V_{S^3}\right]}{R^2\sin^2\chi},
\qquad
\frac{V(\chi)}{V_{S^3}} = \frac{2\chi-\sin(2\chi)}{2\pi}.
$$

i.e. a point mass plus a uniform *negative* background of equal total mass.  On a
compact space a bare point mass is inconsistent (its flux has nowhere to end), and
in comoving cosmological simulations the homogeneous mean density is already part
of the Friedmann expansion  --  peculiar forces must be sourced by fluctuations only.
This is the exact analogue of dropping the $k=0$ mode in $T^3$ Ewald summation.

The compensated kernel reduces to the Newtonian $GM/r^2$ as $\chi\rightarrow 0$
($r=R\chi$) and goes
smoothly to zero at the antipode.  The direction is the unit geodesic tangent at
the field particle pointing toward the source.  The geodesic distance is
$$
\chi=\arccos(p\cdot q),
$$
where $p$ and $q$ are unit quaternions.

> **Conformal Jacobian (the force-to-drift mapping).** The kernel above is the
> *physical geodesic* acceleration, but the integrator can drift particles in the
> flat stereographic chart too. The stereographic map is conformal,
>
> $$
> ds^2=\Omega^2 d\mathbf{x}_{\mathrm{stereo}}^2,
> \qquad
> \Omega=\frac{2R^2}{R^2+r^2}=1+q_0.
> $$
>
> Thus the coordinate acceleration is $a_{\mathrm{coord}}=a_{\mathrm{phys}}/\Omega$.
> Each PDS force is divided by $\Omega(r_i)$ for its target particle $i$, where
> $q_0$ is the quaternion scalar part of that particle.


### Exact Image Summation

$S^{3}$ is compact: every source has exactly 119 non-trivial $I^*$ images, so  --  unlike the
infinite lattice sums of $T^{3}$  --  the image sum is **finite and exact**.  For
IS_PERIODIC $\geq$ 2 StePS sums the compensated force over **all 120 images of every
source**, including the particle's own self-images.  No Ewald table is involved.

Two structural facts worth knowing:

- **Homogeneity / zero self-force:** the self-image distances
  $\chi(q,g\cdot q)=\arccos(\mathrm{Re}(g))$ do not depend on $q$, and each image shell is symmetric
  around the particle, so the self-image force vanishes identically everywhere.
- **Anisotropy:** the 119-image correction is *not* isotropic; its radial and
  transverse components vary with direction near the domain boundary. This is
  why no 1D table can replace the exact sum. For a discussion of residual
  gravity in PDS, see [Roukema and Rozanski (2009)](https://scixplorer.org/abs/2009A%26A...502...27R/abstract).

For IS_PERIODIC = 1 (nearest-image mode, fast tests) only the
single closest $I^*$ image of each source contributes, with the same compensated
kernel.

### Randomized Barnes-Hut force calculation

Randomization can reduce artifacts associated with the Barnes-Hut tree. With
`USE_BH` and `RANDOMIZE_BH`, each force evaluation samples a uniform unit
quaternion $s$ and applies the right action $q\mapsto qs$. This is an $S^3$
rotation that descends to an isometry of PDS because

$$
(gq)s=g(qs),\qquad g\in I^*.
$$

An arbitrary left rotation would not generally preserve the fixed $I^*$
identifications. Rotated particles are wrapped into the fundamental domain
for tree construction; the inverse wrap and right rotation are applied to the
4D force tangent before the original-coordinate force is returned. The sampled
quaternion is printed on each MPI rank. Simulation positions are not modified.
The temporary rotated positions, wrap indices and (on CUDA) raw tangents require
additional memory when randomization is enabled.

---

## Building StePS with PDS Support

Enable PDS by uncommenting one line in your Makefile:

```makefile
OPT += -DPOINCARE_DODECAHEDRAL  # Poincare Dodecahedral Space (S^3/I*).
```

No other Makefile changes are needed. PDS is mutually exclusive with
`-DPERIODIC` and `-DPERIODIC_Z`; compile a separate binary for PDS runs.

For the optional intrinsic integrator, enable the

```makefile
OPT += -DPDS_INTRINSIC
```

compile-time option. It makes particles drift along $S^3$ geodesics, at the
cost of increased integration time. This can be important at small curvature
radius, but for setups with $R_{\mathrm{curv}}>10 \mathrm{Gpc}$ the error
caused by the Euclidean chart drift is negligible.

### Recommended Makefile settings

```makefile
OPT += -DPOINCARE_DODECAHEDRAL
OPT += -DUSE_BH=0.44 # Use the Barnes-Hut (OctTree) method for force calculation with an opening angle of 0.44
OPT += -DRANDOMIZE_BH=1234567 # Randomize the BH tree to avoid artifacts.
OPT += -DHAVE_HDF5             # HDF5 I/O support
OPT += -DCOSMOPARAM=0          # standard LambdaCDM parameterization
EWALD_INTERPOLATION_ORDER=2    # not used in PDS, safe to leave at default
```

---

## Parameter File

PDS simulations use the same `.param` format as other StePS modes.  The key parameters are:

| Parameter | Meaning | Typical value |
|---|---|---|
| `IS_PERIODIC` | 1 = nearest-image only; $\geq$ 2 = exact 120-image summation | 2 |
| `COSMOLOGY` | 1 for cosmological integration | 1 |
| `Omega_m` | Matter density | 0.3201 |
| `Omega_lambda` | Cosmological constant | 0.6979 |
| `Omega_r` | Radiation density | 0.0 |
| `HubbleConstant` | $H_0$ in $\mathrm{km s^{-1} Mpc^{-1}}$ | 67.66 |
| `PDS_R_CURV` | Curvature radius of $S^{3}$, in Mpc or Mpc/h according to `H_INDEPENDENT_UNITS` | 33000.0 |
| `L_BOX` | Not used for PDS geometry or forces; retained in output metadata | 6600.0 |
| `R_SIM` | Not used for PDS geometry or forces; retained in output metadata | 960.0 |
| `PARTICLE_RADII` | Plummer softening length in Mpc or Mpc/h according to `H_INDEPENDENT_UNITS` | (from IC generator) |
| `ACC_PARAM` | Relative force accuracy parameter | 0.0125 |
| `STEP_MIN` | Minimum time step | 0.00002 |
| `STEP_MAX` | Maximum time step | 0.03125 |

### Setting PDS_R_CURV

For a PDS geometry consistent with a closed FLRW background, the curvature
radius R is related to the curvature density parameter by:

$$
\Omega_k=1-\Omega_{\mathrm{tot}}<0,
\qquad
R=\frac{c}{H_0\sqrt{|\Omega_k|}}.
$$

StePS warns, but continues, if the supplied radius and background disagree.

For `H_INDEPENDENT_UNITS 1`, give `PDS_R_CURV` in Mpc/h; StePS divides it
by $h=H_0/100$, with $H_0$ set by `HubbleConstant`, for internal calculations. The curvature check
uses the converted radius, and snapshot curvature metadata is written back in
Mpc/h (including the `R_curvature_Mpc` HDF5 attribute). For existing
Hubble-independent runs whose parameter file used a radius in Mpc, multiply
that value by `h` to keep the same physical radius. `R_SIM` does not limit the
PDS domain or the tree.

---

## Quick Start Example

### 1. Compile

```bash
cp Template-LinuxGCC-Makefile Makefile
vim Makefile # Edit Makefile: uncomment -DPOINCARE_DODECAHEDRAL, set library paths
make -j 4 #using 4 jobs during the compile
```

### 2. Prepare a parameter file

Save the following as `examples/PDS_test.param`:

```
Cosmological parameters:
------------------------
Omega_b         0.048972
Omega_lambda    0.6894
Omega_m         0.3106
Omega_r         0.0
HubbleConstant  67.702
a_start         0.03125
a_max           1.0

Simulation parameters:
-----------------------
COSMOLOGY       1
IS_PERIODIC     2
COMOVING_INTEGRATION    1
PDS_R_CURV      310
L_BOX           620
R_SIM           97.3893722613
IC_FILE         ./examples/ics/IC_PDS_131k_R310.hdf5
IC_FORMAT       2
OUT_DIR         ./examples/PDS_N131k_R310/
OUT_LST         ./outputs-steps.txt
OUTPUT_TIME_VARIABLE    1
OUTPUT_FORMAT   2
REDSHIFT_CONE   0
MIN_REDSHIFT    0.0003012504
ACC_PARAM       0.005
STEP_MIN        0.00002
STEP_MAX        0.03125
PARTICLE_RADII  0.08359517772
FIRST_T_OUT     5.0
H_OUT           0.50
H_INDEPENDENT_UNITS     0
RESTART		0
```

The provided example is extremely small ($R_{\mathrm{curv}}=310 \mathrm{Mpc}$),
so consider using the `-DPDS_INTRINSIC` compile-time option.

### 3. Generate initial conditions

For PDS initial-condition generation and configuration, use the separate
[stepsic project](https://github.com/eltevo/stepsic); its documentation
contains the details. A small example initial-condition file for a first test
is available at `StePS/examples/ics/IC_PDS_131k_R310.hdf5`.

### 4. Run

Create an output directory for the simulation

```bash
mkdir -p ./examples/PDS_N131k_R310/
./build/StePS examples/PDS_test.param
```

For a GPU run, the trailing argument is the number of GPUs; see the
[CUDA executable instructions](../../README.md#cuda-executable):

```bash
mpirun -np 1 ./build/StePS_CUDA examples/PDS_test.param 2
```

At startup, StePS will print:

```
+-----------------------------------------------------------------------------------------------+
|   _____ _       _____   _____                                                                 |
|  / ____| |     |  __ \ / ____|                                                                |
| | (___ | |_ ___| |__) | (___                                                                  |
|  \___ \| __/ _ \  ___/ \___ \                                                                 |
|  ____) | ||  __/ |     ____) |                                                                |
| |_____/ \__\___|_|    |_____/                                                                 |
|StePS v3.0.0.0                                                                                 |
| (STEreographically Projected cosmological Simulations)                                        |
+-----------------------------------------------------------------------------------------------+
| Copyright (C) 2017-2026 Gabor Racz et al.                                                     |
|       Department of Physics, University of Helsinki | Helsinki, Finland                       |
|       Jet Propulsion Laboratory, California Institute of Technology | Pasadena, CA, USA       |
|       Department of Physics of Complex Systems, Eotvos Lorand University | Budapest, Hungary  |
|       Department of Physics & Astronomy, Johns Hopkins University | Baltimore, MD, USA        |
|                                                                                               |
| Build date: 2026-12-17 Thursday 15:02 EET                                                     |
| Compiled with: g++ (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0                                    |
| Git branch: master                                                                            |
| Git commit: 0541cf445a8d2e3e9b2a9f43a57d3274fb86498d                                          |
+-----------------------------------------------------------------------------------------------+

+---------------------------------------------------------------+
| StePS comes with ABSOLUTELY NO WARRANTY.                      |
| This is free software, and you are welcome to redistribute it |
| under certain conditions. See the LICENSE file for details.   |
+---------------------------------------------------------------+

Running on lx4-528-31380.ad.helsinki.fi.

Compile-time options:
        Using CUDA capable GPUs for force calculation.
        Force calculation: PDS Barnes-Hut tree on GPU(s).
        Single precision (32bit) force calculation.
        C2-Wendland softening. (Wendland, 1995)
        Poincare Dodecahedral Space topology. (S^3/I* space)
                Using intrinsic quaternion operations during the KDK integration.
                Note: The free particles are drifted along the geodesics of S^3.
        Force calculation method: Randomized Barnes-Hut tree (Octree) algorithm.
                Octree opening angle (theta): 0.44
                Random seed: 1234567
        Background cosmology: FLRW cosmology with Standard Lambda-Cold Dark Matter parametrization. (LCDM)

Running in OpenMP mode (Number of MPI tasks: 1).

Reading parameter file...
...done.

Cosmological parameters:
------------------------
Omega_b         0.048972
Omega_lambda    0.689400
Omega_m         0.310600
Omega_r         0.000000
Omega_dm        0.261628
Omega_k         0.000000
H0              67.702000(km/s)/Mpc
a_start         0.03125000000000        (z_start = 31.000000)

The parameters of the simulation:
---------------------------------
Boundary condition              2
PDS curvature radius            310.000000 Mpc
Simulation radius               97.389374 Mpc
Maximal scale factor            1.000000
Accuracy parameter              0.0049999999
Minimal timestep length         0.0000200000 Gy
Maximal timestep length         0.0312500000 Gy
Initial conditions              ./examples/ics/IC_PDS_131k_R310.hdf5
Output directory                ./examples/PDS_N131k_R310/
Comoving integration            1
PDS curvature radius            310 Mpc

WARNING: PDS geometry / background cosmology are inconsistent.
    Omega_m + Omega_lambda + Omega_r = 1.000000  =>  Omega_k = +0.000e+00 (flat or open),
    but POINCARE_DODECAHEDRAL declares a finite curvature radius of 310 Mpc,
    which requires a CLOSED background: Omega_k = -(c/H0/R_curv)^2 = -204.0399
    (c/H0 = 4428.12 Mpc).  The expansion history will be integrated as if
    Omega_k = +0.000e+00, so the topology will be inconsistent with the background.
Continuing anyway.

Wall-clock time limit           0.00 h
H independent units             0

PDS: Binary icosahedral group I* generated (120 elements).
PDS (S^3/I*) exact 120-image force summation is on (background-compensated kernel).
Determining the output times...
Output list not found. Using the FIRST_T_OUT and H_OUT variables for calculating the output redshifts.

The IC is in HDF5 format
Reading the ./examples/ics/IC_PDS_131k_R310.hdf5 IC file...
        The number of particles:        131072
        Allocating memory for the particle data arrays...
        Reading /PartType1/Coordinates
                Data stored in doubles.
        Reading /PartType1/Velocities
                Data stored in doubles.
        Reading /PartType1/Masses
                Data stored in doubles.
        Reading /PartType1/Quaternions
                Data stored in doubles.
...done

The particle masses are consistent with the cosmological parameters set in the parameter file:
rho_part/rho_cosm - 1 = -1.261028e-08
```

Note the warning message that notifies that the simulated dodecahedron is too small for the provided cosmological parameters. This is an intentional choice, since a realistic, $R_{\mathrm{curv}}=33\mathrm{Gpc}$ simulation would be too large for a simple example run.

### 5. Read output snapshots

Once the simulation is completed, the generated snapshot files can be found in the output folder. These are in gadget-compatible StePS hdf5 format, and they can be opened with a compatible software like [gadgetviewer](https://github.com/jchelly/gadgetviewer).

---

## Additional information

### IS_PERIODIC Levels

| IS_PERIODIC | Mode | Use case |
|---|---|---|
| 1 | Nearest image only (compensated kernel) | Fast tests |
| $\geq$ 2 | Exact 120-image summation (compensated kernel) | Science runs |

All values $\geq$ 2 are equivalent: the image sum over the compact
$S^{3}$ is exact, so there are no Ewald resolution levels (and no cached table).
The exact mode costs approximately $2.3\times$ a nearest-image force evaluation.

---

### Integration and force conventions

#### Time integrator

The standard KDK integrator uses Cartesian stereographic coordinates and
velocities. The PDS force and wrapping state use quaternion
positions, while the drift is performed in the stereographic chart. This
approximation is appropriate for small simulation domains and small time steps.
The user-facing force and velocity conformal mappings are described below.

#### Intrinsic integrator

The optional `-DPDS_INTRINSIC` build uses a unit quaternion $q$ for position
and a physical peculiar velocity $U$ tangent to $S^3$ as the canonical
particle state:

$$
q\cdot q=1,
\qquad U\cdot q=0,
\qquad \frac{dq}{dt}=\frac{U}{R}.
$$

Here $U$ is a 4D tangent vector at $q$, and $|U|$ is the physical speed.
Cartesian coordinates $x$ and velocities $v$ are derived buffers refreshed
from $(q,U)$ before force, tree, and snapshot operations.

| KDK phase | Standard chart-based integration | Intrinsic integration |
|---|---|---|
| Kick | Update the chart velocity $v$ with the force and Hubble drag | Update $U$ with the force and Hubble drag in $T_qS^3$, then project it back onto the tangent space |
| Drift | Straight-line chart step, $x\rightarrow x+vh$ | Exact geodesic exponential map with parallel transport of $U$ |
| Wrap | Wrap the position and transform chart velocity with the stereographic Jacobian | Wrap $q$ and rotate $U$ by the differential of the corresponding $I^*$ isometry |
| Force | Push the 4D geodesic tangent into the stereographic chart | Use the raw 4D geodesic tangent, without the chart Jacobian |

The geodesic drift preserves the unit-quaternion and tangent constraints,

$$
|q|=1,\qquad U\cdot q=0,\qquad |U|=\mathrm{constant}
$$

for free motion. The exponential map advances the great-circle trajectory
exactly for the selected timestep; reducing the timestep is not needed to
make the free drift more geodesic.

##### Force convention in intrinsic mode

With `-DPDS_INTRINSIC`, the force routines return the raw geodesic tangent.
They do not apply the stereographic pushforward given in
[Force direction projection](#force-direction-projection), because the drift
is performed on $S^3$ rather than in the chart.

Only the three spatial components of the tangent are stored in the force
buffer. The missing scalar component is recovered using $t\cdot q=0$:

$$
t_0=
-\frac{t_1q_1+t_2q_2+t_3q_3}{q_0}.
$$

This reconstruction is well-conditioned within the fundamental domain,
where $q_0\geq0.95$, and avoids widening the MPI and CUDA force buffers to
four components.

##### When to use the intrinsic integrator

The standard chart-based integrator remains the default for typical PDS
domains. The intrinsic option is most relevant when the simulated region is
large compared with the curvature radius, so that $r/R$ is no longer small.
The chart-drift error grows approximately as $(r/R)^3$; for domains reaching
$r/R\gtrsim0.3$, the intrinsic geodesic drift provides a principled way to
reduce this source of integration error. For smaller domains, the standard
integrator is generally sufficient, and the intrinsic mode's additional
computational cost may not provide a measurable improvement.

---

### Force direction projection

A 4D geodesic tangent $t$ at quaternion $q$ is projected into the
stereographic chart with

$$
dx_i=
\frac{R t_{i+1}-x_i t_0}{\Omega},
\qquad
\Omega=1+q_0=
\frac{2R^2}{R^2+r^2},
\quad i=1,2,3.
$$

The scalar $e_0$ component is obtained from the tangent condition:

$$
t_0=
-
\frac{t_1q_1+t_2q_2+t_3q_3}{q_0}.
$$

---

### Force softening

PDS applies the cubic-spline or C2 softening kernel to the areal radius

$$
A=R\sin\chi,
$$

rather than to an independent Cartesian distance. The pairwise support radius
is

$$
\beta=\epsilon_i+\epsilon_j,
\qquad
\epsilon_i=
\epsilon_{\mathrm{StePS}}
\left(\frac{M_i}{M_{\min}}\right)^{1/3}
$$

where $\epsilon_{\mathrm{StePS}}$ is the particle softening radius PARTICLE\_RADII. For equal masses, the StePS support radius is $2 \epsilon_{\mathrm{StePS}}$.
Gadget uses a Plummer-equivalent softening whose spline support is
$2.8\epsilon_{\mathrm{Gadget}}$. Matched resolution therefore requires

$$ 2 \epsilon_{\mathrm{StePS}} = 2.8\epsilon_{\mathrm{Gadget}}, \qquad \epsilon_{\mathrm{StePS}} = 1.4\epsilon_{\mathrm{Gadget}}. $$

The softening is mass-dependent in StePS. It is constant per particle type
in Gadget, so zoom loads require particular care when converting parameters.

---

### Native quaternion initial conditions

If `/PartType1/Quaternions` is present, StePS uses that dataset as the PDS
particle state and derives Cartesian coordinates from the wrapped quaternions.
Snapshot coordinates are a visualization and post-processing representation.

If the quaternion dataset is absent, StePS reconstructs $q$ from Cartesian
stereographic coordinates using inverse stereographic projection.

---

### Initial particle load

A Cartesian grid cannot tile PDS consistently: opposite dodecahedron faces are
identified with a twist rather than by translational periodicity, and clipping
a grid to the fundamental domain introduces preferred directions. Glass
particle loads avoid the grid's lattice structure and can be generated with
StePS's PDS glass-making build.

For large simulations with
$R_{\mathrm{curv}}>5 \mathrm{Gpc}$, a zoom-in load is needed to reach useful
high-resolution mass scales; see the [PDS zoom-in guide](../zoom-in/PDS_zoom_in.md).

---

## Background Reading

- Caillerie, S. et al. (2007) "[A new analysis of the Poincare dodecahedral space model](https://scixplorer.org/abs/2007A%26A...476..691C/abstract)", *Astronomy & Astrophysics* 476, 691-696.
- Luminet, J.-P. et al. (2003) "[Dodecahedral space topology as an explanation for weak wide-angle temperature correlations in the cosmic microwave background](https://scixplorer.org/abs/2003Natur.425..593L/abstract)", *Nature* 425, 593-595.
- Roukema, B. F., Bulinski, Z., and Gaudin, N. E. (2008) "[Poincare dodecahedral space parameter estimates](https://scixplorer.org/abs/2008A%26A...492..657R/abstract)", *Astronomy & Astrophysics* 492, 657-673.
- Roukema, B. F. and Kazimierczak, T. A. (2011) "[The size of the Universe according to the Poincare dodecahedral space hypothesis](https://scixplorer.org/abs/2011A%26A...533A..11R/abstract)", *Astronomy & Astrophysics* 533, A11.
- Roukema, B. F. and Rozanski, P. T. (2009) "[The residual gravity acceleration effect in the Poincare dodecahedral space](https://scixplorer.org/abs/2009A%26A...502...27R/abstract)", *Astronomy & Astrophysics* 502, 27-35.
- Gomero, G. I. et al. (2016) "[Limits of the circles-in-the-sky searches in the determination of cosmic topology of nearly flat universes](https://scixplorer.org/abs/2016PhRvD..94d3501G/abstract)", *Phys. Rev. D* 94, 043501.
- Lehoucq, R. et al. (2002) "[Eigenmodes of three-dimensional spherical spaces and their application to cosmology](https://scixplorer.org/abs/2002CQGra..19.4683L/abstract)", *Class. Quantum Grav.* 19, 4683.
