# PDF guide sources

Markdown guides live in `../topologies/` and `../zoom-in/`. This directory
contains the Pandoc LaTeX template used to build PDFs, the build Makefile, and
the original detailed PDS zoom geometry derivation.

With Pandoc and XeLaTeX installed, run:

```sh
make
```

PDFs are written to the ignored `build/` directory. Build one guide with, for
example:

```sh
make build/PDS_zoom_in.pdf
```

To select another Pandoc executable, use `make PANDOC=/path/to/pandoc`.
