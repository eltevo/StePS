# $T^3$ topology in StePS

## Overview

The three-torus $T^3=S^1\times S^1\times S^1$ is a non-trivial fully periodic
topology, supported before StePS v1.0.0.0. It is widely used in other cosmological
N-body codes, and it is represented by a periodic three-dimensional box.
Opposite faces are identified by translations through the box periods; for
a cubic box, each period is `L_BOX`. The topology is compact and has no
physical outer boundary.

Periodic simulations are useful for controlled comparisons and statistically
homogeneous volumes. However, the cubic image lattice preserves only the
symmetries of the cube, so periodic forces and the resulting structure
formation can contain direction-dependent effects. Moreover, since the simulation
volume lacks the $SO(3)$ symmetry, the angular momentum is not conserved in such
simulations.

## Initial conditions

Use a regular periodic particle grid or a periodic glass, with particles
wrapping across all three box dimensions. The mass resolution is normally
uniform throughout the box. A radial stereographic zoom profile is not
appropriate for a fully periodic cube without a separate topology-aware
refinement scheme. Cosmological initial conditions can be generated with
software such as [monofonIC](https://github.com/cosmo-sims/monofonIC) or
[2LPTic](https://github.com/manodeep/2LPTic). Ensure that the generated
periodic box, particle count, cosmology, units, and output format match the
StePS parameter file.

## Ewald force and interpolation

The gravitational force includes the infinite lattice of periodic images.
StePS calculates the Ewald force correction to the nearest-image Newtonian
interaction, stores that correction in a three-dimensional lookup table, and
interpolates it during force evaluation. The table respects the cubic
symmetries of the periodic lattice and can be cached in HDF5 for reuse.

`EWALD_INTERPOLATION_ORDER` selects the lookup interpolation scheme:

| Value | Interpolation |
|---|---|
| `0` | Nearest-grid-point (NGP) |
| `2` | Cloud-in-cell (CIC) |
| `4` | Triangular-shaped-cloud (TSC) |

With the Barnes-Hut solver, the tree is built from the particles after a
random translation within the periodic box when `RANDOMIZE_BH` is enabled.
Coordinates are wrapped periodically and the shift is undone after force
evaluation. This randomizes the tree partition relative to the box grid
between force evaluations, reducing sensitivity to tree alignment while
preserving periodic boundary conditions.

Build flags and Ewald settings are listed in the
[main README](../../README.md#boundary-conditions-and-topology); general
force-solver options are in its
[Force Solvers section](../../README.md#force-solvers).

## Further reading

- Racz et al., ["The anisotropy of the power spectrum in periodic
  cosmological simulations"](https://arxiv.org/abs/2006.10399).
- Racz and Sawala, ["The box within the Universe: anisotropies in periodic
  cosmological simulations I. Dark-matter-only simulations"](https://arxiv.org/abs/2611.08223).
- Farrar and Melott, ["Gravity in twisted space"](https://scixplorer.org/abs/1990ComPh...4..185F/abstract),
  *Computers in Physics*, 4, 185-189 (1990).
