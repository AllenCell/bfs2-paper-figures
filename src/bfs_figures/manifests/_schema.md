# Manifest schema

One YAML file per released artifact (a tidy CSV, a set of masks, a model). The
manifest is the only place a path to primary data appears; nothing else in this
repository hard-codes an `F:` path.

`source_path` stays the workstation path where the run happened. Do not rewrite it to
the archive: `build-data-provenance` resolves it through `release/vast_path_map.tsv` and
`release/external_sources.tsv` and prints where the data are kept now (the VAST paper
archive, or a raw acquisition's public URL in the paper's data release) beside it.

```yaml
name:          # slug, matches the filename
title:         # one line, human-readable
kind:          # tidy-csv | masks | model | figure-source
produced_by:   # the exact command, verbatim, that made this
source_path:   # where the run read its primary data (workstation path, Windows form)
local_path:    # POSIX path under this repo's data/, if committed
sha256:        # of local_path, when committed
s3uri:         # public deposit; null until deposited
n_rows:        # for tidy CSVs
related_figures: [ ... ]
columns:       # every column, described in prose
  column_name: description
notes:         # caveats a reader must know before using this
```

`bfs-figures build-data-provenance` reads every manifest here and writes
`docs/data_provenance.md`. A figure whose data has no manifest is a figure whose
numbers cannot be traced.
