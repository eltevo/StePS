# PDS glass initial loads

`GenerateIC_for_PDSGlassMaking.py` creates homogeneous or zoom-in particle
loads for Poincare dodecahedral space, S^3/I*. Run from
`tools/GenerateIC_for_3DSphericalGlassMaking`:

```bash
cd tools/GenerateIC_for_3DSphericalGlassMaking
conda run -n astropy-env python GenerateIC_for_PDSGlassMaking.py \
  yamlfiles/GlassIC_PDS_random.yaml
```

Set a new `BASEOUT` before running; the generator opens the named output for
writing. `.hdf5` and seven-column `.dat` are supported. The homogeneous
[example](../yamlfiles/GlassIC_PDS_random.yaml) uses `NPART` equal-mass
particles, while the [zoom example](../yamlfiles/GlassIC_PDS_zoom.yaml) uses
`zoom_glass.enabled: true`, `NRBINS` and a fixed `NSHELL` count per shell.
Zoom output also includes `.zoom.json`, `.zoom-shells.csv` and `.zoom-map.csv`.

`PDS_R_CURV` is the radius of the covering S^3 in Mpc, not the inradius of
the dodecahedron. `RANDSEED`, `HUBBLE_CONSTANT` and `OMEGA_M` set the sampling
and cosmology. When `IGNORE_CURVATURE: false`, the curvature and Lambda terms
are derived consistently from the radius; when true, `OMEGA_L` is required and
the background cosmology can be chosen independently.

Use `GetMassResolution.py <generator.yaml>` to inspect the requested mass
profile and estimated particle count before allocating a large zoom load.
The supplied zoom example requests about 21 million particles and is not a
small test. PDS generation uses NumPy and PyYAML; zoom generation additionally
uses the shared `tools/Utils/pds_zoom.py` and SciPy, while HDF5 output requires
h5py. `GetMassResolution.py` also needs Matplotlib.

To pre-relax the result, see the [relaxation guide](RelaxZoomInitialLoad.md).
Supply the matching generator YAML for a zoom load. Large PDS zoom relaxation
is experimental and has not been validated at the example's scale.
