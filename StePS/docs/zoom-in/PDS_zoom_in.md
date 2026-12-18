# PDS $S^3/I^*$ zoom-in

## Scope and coordinates

The PDS zoom generator builds a pre-glass particle load on the quotient space
$S^3/I^*$, with a refined quotient-geodesic ball, transition, constant-resolution
buffer, and homogeneous exterior. Glass relaxation and cosmological
perturbations are separate stages. Lengths below are comoving Mpc, particle
masses are in $10^{11}M_\odot$, and the scale factor for the load is one.

Let $R$ be the curvature radius of the covering three-sphere and $q$ a unit
quaternion. StePS stereographic coordinates $\mathbf{x}$ and their inverse are

$$
q_0=\frac{R^2-|\mathbf{x}|^2}{R^2+|\mathbf{x}|^2},\qquad
\mathbf{q}=\frac{2R\mathbf{x}}{R^2+|\mathbf{x}|^2},\qquad
\mathbf{x}=\frac{R\mathbf{q}}{1+q_0}.
$$

The PDS fundamental domain is the Voronoi cell of the identity in the
binary-icosahedral group $I^*$ of order 120. Its volume is
$V_{\mathrm{PDS}}=\pi^2R^3/60$. The generator samples in $S^3$ and folds positions into
that cell; it does not fill a flat Euclidean dodecahedron.

## Centre and quotient distance

The zoom centre may be the fundamental-domain centre or an allowed
stereographic position `q_c`. The quotient-geodesic angular distance to that centre is

$$
\chi(q,q_c)=\arccos\left(\max_{g\in I^*}q\cdot(gq_c)\right).
$$

Physical distance is $r=R\chi$. The shortest non-identity displacement has
angular length $\pi/5$, so the injectivity radius is $R\pi/10$. The zoom ball
must remain strictly inside the injectivity radius. By default an additional
safety factor limits it to 0.8 of that radius. A ball can cross a coordinate
cell face without crossing the quotient cut locus; generated points are
wrapped to the fundamental domain using the simulator's group convention.

## Radial map and mass profile

Geodesic polar coordinates around the zoom centre have metric

$$
ds^2=R^2\left(d\chi^2+\sin^2\chi\,d\Omega^2\right),\qquad
V(<\chi)=2\pi R^3F(\chi),\qquad
F(\chi)=\chi-\frac{\sin(2\chi)}{2}.
$$

The central radial map is the Mobius map

$$
\chi=f_M(\omega)=2\arctan\left(\Lambda\tan(\omega/2)\right),\qquad 0<\Lambda<1.
$$

It has central volume Jacobian $\Lambda^3$. A map that is the identity outside a
finite zoom ball cannot have a Jacobian everywhere below unity inside while
remaining regular: it would reduce the ball's integrated volume. The
implementation therefore matches a nondecreasing physical-resolution
Jacobian to unity in the buffer, rather than forcing the auxiliary coordinate
to match the physical radius. The transition uses a smooth quintic blend; the
remaining map is integrated numerically and checked for a positive derivative.

Shell boundaries are equally spaced in either `omega` or the auxiliary volume
coordinate `F(omega)`. The physical shell volume is calculated exactly from its
geodesic boundaries. Each retained shell has exactly `NSHELL` random
directions and $S^3$-volume-uniform radii; for all but the final shell,
$m_i=\bar{\rho}V_i/\mathrm{NSHELL}$. `NRBINS` sets the nominal radial grid; a central
cutoff can reduce the retained shell count.

## Optional high-resolution central ball

`zoom_glass.constant_resolution_radius_mpc` accepts a geodesic radius, `auto`,
or zero (disabled). A manual radius is exact; the retained shells are re-spaced
from it to the zoom boundary. In automatic mode, the planner scans adjacent
nominal shell masses from outside inward for an outer/inner ratio above
`constant_resolution_max_mass_ratio` (default 1.25). If no pair exceeds the
threshold, it adds no central ball. It can move the selected radius outward
when integer particle-count rounding would violate the configured ratio.

For central volume $V_c$ and first retained shell mass $m_1$, the central
particle count and mass are

$$
N_c=\left\lceil\frac{\bar{\rho}V_c}{m_1}\right\rceil,\qquad
m_c=\frac{\bar{\rho}V_c}{N_c}.
$$

Thus the central volume has the target mean density and a single particle mass
no greater than the first shell's mass, up to rounding at the interface.

## Exterior and mass conservation

The exterior particle count is derived from the final shell's volume, not
`NPART`. The final shell and exterior receive a shared mass to conserve total
PDS mass despite integer exterior-count rounding. Their local densities can
therefore differ slightly from the mean; the correction is recorded and
reported. Total count is
`N_c + N_retained NSHELL + N_ext`.

The saved zoom particles are ordered by azimuth in the zoom centre's local
quaternion frame, using the nearest PDS image for each particle. HDF5 IDs
follow that order, and ASCII output uses the same row order. Sorting needs
additional memory; check the estimate before creating large loads.

## Configuration and checks

Use a YAML file with `BOUNDARY: "PDS"` and an enabled `zoom_glass` section.
Specify `PDS_R_CURV`, cosmological parameters, centre, zoom radius, `NSHELL`,
`NRBINS`, radial binning, random seed, and output filename. The filename
extension selects `.hdf5` or `.dat`. `GetMassResolution.py` builds the same
plan without allocating particle arrays and reports the mass-radius profile
and estimated storage.

Check monotonic shell masses, adjacent mass ratios, the exterior join, total
mass, and particle counts before generating a large realization. After glass
relaxation, check density, spacing, shell structure, boundary wrapping, and
mass segregation; the pre-glass profile does not certify the relaxed result.

## Related source material

- [PDS topology guide](../topologies/PDS_guide.md)
- [Geometry derivation in LaTeX](../latex/S3_PDS_zoom_geometry.tex)
- [PDS article references](../StePS_articles/README.md)
