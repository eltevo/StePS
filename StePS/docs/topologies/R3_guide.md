# $\mathbb{R}^3$ topology in StePS

## Overview

The $\mathbb{R}^3$ mode represents ordinary, flat, non-periodic space and is StePS's
main topology for compactified cosmological simulations. It has no identified
faces and no periodic image lattice. The simulation uses a finite particle
load to represent a larger open universe; the load and its resolution profile
are numerical choices, not a compact spatial topology.

## Geometry and particle load

StePS uses a stereographic radial coordinate to map an unbounded Euclidean
radius $r$ to a finite compact coordinate $\omega$:

$$
\omega=2\arctan(r/D_S),
\qquad
r=D_S\tan(\omega/2),
$$

where $D_S$ is the compactification scale set by the initial-condition
generator. Particle directions are unchanged. Increasing intervals in
$\omega$ correspond to increasingly large physical radial intervals, allowing
the particle mass and spatial resolution to decrease smoothly with distance.
The positions are decompactified before the simulation evolves them using the
ordinary $\mathbb{R}^3$ force law. Since the Hamiltonian in this topological
manifold invariant to $SO(3)$ rotations, the angular momentum vector is
conserved in these simulations.

An $\mathbb{R}^3$ cosmological load requires a radial zoom profile: a high-resolution
central region is joined to progressively lower-resolution outer shells.
This avoids a sharp, uniform-mass cutoff at the simulation boundary and
reduces boundary effects while retaining a large-scale environment. See the
[R3 zoom-in guide](../zoom-in/R3_zoom_in.md) for the radial map, shell
masses, and central constant-resolution region.

## Force and comoving background

Particle interactions use the softened Newtonian force. In comoving
cosmological runs, StePS adds a radial term proportional to position to remove
the contribution of the homogeneous mean density from the finite spherical
force sum. In the force units used internally, its coefficient is
$4\pi\bar{\rho}_m/3$, so the correction is proportional to
$\mathbf{x}$ and prevents the background density represented by the finite
load from acting as a spurious peculiar force.

With the Barnes-Hut solver, an optional radial force correction can account
for residual bias from the finite tree approximation. It is estimated from a
glass distribution and enabled through the radial-correction parameters
described in the [main README](../../README.md#barnes-hut-parameters).
For solver choices and build options, see the
[Force Solvers section of the main README](../../README.md#force-solvers).

When `RANDOMIZE_BH` is enabled, each force evaluation rotates the particle
coordinates around a randomly oriented axis. The axis is sampled uniformly
over the sphere and the rotation angle uniformly from $0$ to $\pi$. The
octree's root-domain centre is also shifted independently in each coordinate
by a value from $[-R_{\max},R_{\max}]$, where $R_{\max}$ is the outermost
particle radius. StePS rotates the force vectors back after tree evaluation
and restores the original particle coordinates; the shift changes the tree
domain, not the physical particle positions.

## Example simulation

The supplied [R3 example parameter file](../../examples/LCDM_SP_1860_com_VOI100.param)
uses the HDF5 initial conditions
`examples/ics/IC_LCDM_SP_1860Mpc_Nr224_Nhp32_ds105_z63_VOI100.hdf5`.
It configures a comoving $\mathbb{R}^3$ run with `IS_PERIODIC 0`. Its cosmology,
softening, output schedule, and radial-force settings are already specified in
the parameter file.

Build the standard non-periodic executable with HDF5 support. For example, to
use a randomized Barnes-Hut tree, configure the Makefile with:

```makefile
OPT += -DUSE_BH=0.44
OPT += -DRANDOMIZE_BH=123456
OPT += -DHAVE_HDF5
```

Then, from the `StePS` directory, build and run the example:

```bash
make -j
mkdir -p ./examples/LCDM_SP_1860_com_VOI100/
./build/StePS examples/LCDM_SP_1860_com_VOI100.param
```

## Further reading

- Racz et al., ["Compactified Cosmological Simulations of the Infinite
  Universe"](https://arxiv.org/abs/1711.04959).
- Racz et al., ["StePS: A Multi-GPU Cosmological N-body Code for
  Compactified Simulations"](https://arxiv.org/abs/1811.05903).
