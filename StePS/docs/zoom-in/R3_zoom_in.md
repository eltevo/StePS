# $\mathbb{R}^{3}$ stereographic zoom-in

## Purpose and radial map

The $\mathbb{R}^3$ zoom load places its finest mass resolution near a selected centre and
lets the particle mass grow smoothly with Euclidean radius. It uses radial
stereographic compactification to construct a finite set of shells while
retaining the ordinary $\mathbb{R}^3$ force and topology.

For `D_S` as used by the generator, physical radius `r` and compact angular
coordinate $\omega$ are related by

$$
\omega=2\arctan(r/D_S), \qquad r=D_S\tan(\omega/2).
$$

The inverse map has derivative $dr/d\omega=(D_S/2)\sec^2(\omega/2)$. Consequently a
constant compact-coordinate bin width maps to larger physical radial
thicknesses at larger radii. For spherical shells,
$V_i=(4\pi/3)(r_{i+1}^3-r_i^3)$; for a fixed number `NSHELL` of particles
per shell, the representative mass is $m_i=\bar{\rho}V_i/\mathrm{NSHELL}$.

## Constant-resolution core and shells

In the spherical constant-$\omega$ mode (`BIN_MODE: 0`), `RCRIT` defines the
constant-resolution central volume. The generator locates the shell boundary
at that radius, estimates the central particle count from the adjacent shell
mass, and adjusts the central mass so the selected sphere has the mean density.
If a suitable periodic glass is supplied, the central particles are drawn from
it and radially rescaled; otherwise the script creates a random uniform
central distribution. Beyond the core, each shell receives `NSHELL` random
directions and a radial displacement within the shell.

The generator also contains a `BIN_MODE: 1` path that divides the finite
compactified volume into equal-volume bins and samples each mapped physical
shell. That mode uses a different radial mass profile and does not use the
`RCRIT` core path. Do not assume both modes produce the same core treatment.


## Practical checks and implementation

Use the same `D_S`, `RCRIT`, `RSIM`, `NRBINS`, `NSHELL`, cosmology, and output
units in the generator and mass-resolution calculator. Inspect the calculated
mass profile before generating a large load; a shell mass is a volume-average
target, not a promise of uniform nearest-neighbour spacing in a finite random
sample. The central periodic glass must contain enough particles at the chosen
cutoff.

Implementation references:

- `tools/GenerateIC_for_3DSphericalGlassMaking/GenerateIC_for_3DSphericalGlassMaking.py`
- `tools/GenerateIC_for_3DSphericalGlassMaking/GetMassResolution.py`
- `tools/Utils/compactification.py`
- Racz et al., ["Compactified cosmological simulations of the infinite
  universe"](../StePS_articles/Racz_et_al_R3_StePS.pdf).
- Racz et al., ["Cylindrical cosmological simulations with StePS"](../StePS_articles/Racz_et_al_S1R2_StePS.pdf).
