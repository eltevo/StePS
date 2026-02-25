# $S^{1}$ $\times$ $\mathbb{R}^2$ cylindrical zoom-in

## Geometry of the refinement

The cylindrical zoom strategy refines toward a central axis while preserving
periodicity along that axis. In cylindrical coordinates, $\rho$ is distance from the $z$ axis, $\phi$ is
azimuth, and $z$ is periodic with length `LZSIM`. The physical volume of a
radial shell spanning $[\rho_i,\rho_{i+1}]$ is

$$
V_i=\pi L_{\mathrm{ZSIM}}(\rho_{i+1}^2-\rho_i^2).
$$

The transverse radius is graded using the stereographic compact coordinate

$$
\omega=2\arctan(\rho/D_S), \qquad \rho=D_S\tan(\omega/2).
$$

Azimuth and axial periodicity are not compactified. The mapping controls only
the resolution profile; it does not create periodicity in the transverse
plane.

## Particle load

In the implemented constant-$\omega$ mode (`BIN_MODE: 0`), `RCRIT` specifies the
central cylinder radius. Its particle count is computed from its volume and
the neighboring shell's target mass, then its single particle mass is
recalculated to preserve the mean density. The interior can use a periodic
glass clipped and rescaled to a cylinder or a random fallback load.

The radial shells outside `RCRIT` each contain `NSHELL` particles, with mass
$m_i=\bar{\rho}V_i/\mathrm{NSHELL}$. Their random cylindrical directions and periodic
`z` coordinates fill the annular shell. This produces high resolution near
the axis and progressively lower resolution farther away.

## Use and limitations

Use the cylindrical topology-specific StePS build and force parameters. Only
the axis direction is periodic; a cubic $T^{3}$ initial condition or force model
does not represent the same topology. The `GetMassResolution.py` helper
calculates the radial shell profile from the same parameters.

The method is suited to filamentary or otherwise axisymmetric targets. Check
the radial force correction and the post-relaxation density profile; a correct
initial shell-mass profile alone does not establish force accuracy or
relaxation quality.

## Further reading and implementation

- Racz et al., ["Cylindrical cosmological simulations with StePS" (A&A,
  2026)](../StePS_articles/Racz_et_al_S1R2_StePS.pdf).
- Generator and profile calculator:
  `tools/GenerateIC_for_3DSphericalGlassMaking/GenerateIC_for_3DSphericalGlassMaking.py`
  and `GetMassResolution.py`.
- Shared inverse-stereographic shell definitions:
  `tools/Utils/compactification.py`.
