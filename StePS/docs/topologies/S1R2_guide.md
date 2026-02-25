# $S^1 \times \mathbb{R}^2$ topology in StePS

## Overview

The cylindrical topology $S^1 \times \mathbb{R}^2$, introduced in StePS v2.0.0.0,
has one periodic direction and two non-compact directions. StePS uses the
$z$ axis for the periodic direction, with period `L_BOX`. The transverse
$(x,y)$ plane has open boundaries and cylindrical symmetry; it is not
periodic and has no transverse image lattice.

This geometry is intended for systems with a preferred axis, such as
filaments, and for studies where a fully periodic cube would impose
unwanted transverse periodicity. Since the Hamiltonian in this topological
manifold invariant to $SO(2)$ rotations, the net angular momentum is conserved
along the `z` axis.

## Geometry and radial refinement

The physical transverse radius is
$\rho=\sqrt{x^2+y^2}$. StePS compactifies it for constructing the finite
particle load:

$$
\omega=2\arctan(\rho/D_S),
\qquad
\rho=D_S\tan(\omega/2).
$$

The azimuth and periodic $z$ coordinate are unchanged. This coordinate map
sets the radial resolution profile; it does not identify points across the
open transverse boundary.

Radial refinement is an essential part of this topology's initial load:
resolution decreases smoothly away from the central axis, avoiding a sharp
edge in the open directions. The refined region is cylindrical rather than
spherical. See the
[Cylindrical zoom-in guide](../zoom-in/S1R2_zoom_in.md) for its shell
geometry and mass profile.

## Force and boundary treatment

Periodic images are included only along $z$. StePS evaluates the singly
periodic gravitational interaction with an Ewald method: a real-space sum
over periodic images is combined with reciprocal-space modes, including the
zero-mode contribution for the open transverse plane. A precomputed
two-dimensional table stores the correction to the nearest-image force as a
function of transverse separation and periodic displacement; it is
interpolated during force evaluation. An optional direct real-space image
sum is available through the `PERIODIC_Z_NOLOOKUP` build option.

In comoving cosmological runs, StePS also applies the radial background
correction in the transverse plane. Its cylindrical lookup table accounts for
the radial force associated with the finite load and Ewald cylinder. There
is no corresponding correction along the periodic axis. The Ewald image
correction and the radial background correction address different parts of
the force calculation.

Build and parameter choices are summarized in the
[main README](../../README.md#boundary-conditions-and-topology), including
the cylindrical Ewald options and radial force-table parameters. General
force-solver options are in the
[Force Solvers section](../../README.md#force-solvers).

When `RANDOMIZE_BH` is enabled, each force evaluation rotates the simulation
around the periodic $z$ axis by an angle sampled uniformly from $0$ to
$2\pi$. The octree's root-domain centre is shifted independently in $x$ and
$y$, each by a value from $[-\rho_{\max},\rho_{\max}]$, where
$\rho_{\max}$ is the largest transverse radius in the particle load. Particle
$z$ coordinates are also shifted by a value from $[-L_{\mathrm{BOX}}/2,
L_{\mathrm{BOX}}/2]$ and wrapped periodically. After force evaluation,
StePS undoes the periodic shift and rotation, restoring the original
coordinates and force directions.

## Example simulation

The supplied [cylindrical example parameter file](../../examples/LCDM_cylindrical_Lz100_D1500.param)
sets `IS_PERIODIC 3`, with `L_BOX 100` and `R_SIM 750`. It uses the provided
HDF5 initial conditions at
`examples/ics/IC_S1R2_D1500_Lz100_D4D35_z127.hdf5` and writes output to
`examples/LCDM_cylindrical_Lz100_D1500/`. The cosmological parameters,
softening, and output schedule are set in the parameter file.

Build the cylindrical executable with HDF5 support. For a randomized
Barnes-Hut run, configure the Makefile with:

```makefile
OPT += -DPERIODIC_Z
OPT += -DUSE_BH=0.44
OPT += -DRANDOMIZE_BH=123456
OPT += -DHAVE_HDF5
```

Then, from the `StePS` directory, build and run:

```bash
make -j
mkdir -p ./examples/LCDM_cylindrical_Lz100_D1500/
./build/StePS examples/LCDM_cylindrical_Lz100_D1500.param
```

The example parameter file names a local glass file for its radial Barnes-Hut
force correction. Update `GLASS_FILE_FOR_BH_FORCE_CORRECTION` to a file
available on your system, or set it to `None` to derive that correction from
the initial conditions.

## Further reading

- Racz et al., ["Cylindrical cosmological simulations with
  StePS"](https://arxiv.org/abs/2602.20787).
