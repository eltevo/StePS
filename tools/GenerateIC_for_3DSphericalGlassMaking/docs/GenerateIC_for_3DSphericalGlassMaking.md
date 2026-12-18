# Spherical and cylindrical glass initial loads

`GenerateIC_for_3DSphericalGlassMaking.py` creates variable-resolution StePS
glass-making inputs for spherical R3 or cylindrical S1 x R2 geometry. Run from
`tools/GenerateIC_for_3DSphericalGlassMaking`: the script imports
`../Utils/` relative to the working directory.

```bash
cd tools/GenerateIC_for_3DSphericalGlassMaking
conda run -n astropy-env python GenerateIC_for_3DSphericalGlassMaking.py \
  yamlfiles/GlassIC_Nr224_Nhp32_D1860.yaml
```

Choose a new `BASEOUT` before running: the generator writes its HDF5 snapshot
there. The example above is large; reduce the resolution for initial tests.
For a cylindrical example see
[`GlassIC_Cylindrical_Lz100_R500_Nz200_Nr300.yaml`](../yamlfiles/GlassIC_Cylindrical_Lz100_R500_Nz200_Nr300.yaml).

Important YAML settings:

* `BOUNDARY`: `SPHERICAL` or `CYLINDRICAL`.
* `D_S`, `RSIM`: compactification diameter and outer radius in Mpc.
  Cylindrical geometry also requires `LZSIM`, the periodic z length in Mpc.
* `NRBINS` and `NSHELL`: radial bins and particle count per outer shell.
  `RCRIT` sets the approximate constant-resolution central region in mode 0.
* `BIN_MODE: 0` uses constant compact-coordinate shell widths.
  Spherical mode 1 uses constant compact-space shell volumes; cylindrical
  mode 1 is not implemented.
* `GLASSFILE`: optional periodic glass used for the central region in mode 0.
  If the named file is absent, the generator uses random central particles.
  Inspect its messages to confirm which path was used.
* `RANDSEED`, `OMEGA_M`, `OMEGA_L`, and `HUBBLE_CONSTANT` specify the random
  seed and background cosmology. `MAKEPLOTS` enables plotting and `SAVEPLOTS`
  controls saving plots.

The generator needs NumPy, PyYAML, Astropy, h5py and pynverse; plots additionally
need Matplotlib. `GetMassResolution.py <generator.yaml>` reports the resolution
profile. To pre-relax the generated snapshot, use the matching
[relaxation guide](RelaxZoomInitialLoad.md) and the same generator YAML; its
shell settings affect radial-profile checks and constraints.
