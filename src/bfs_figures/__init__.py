"""Regenerate every figure in the BFS2 Cell Reports Methods manuscript.

Each display item is one module under :mod:`bfs_figures.workflows.figures`, whose
docstring carries the figure's caption and panel table. The CLI discovers them by
globbing, so there is no registry to keep in sync::

    bfs-figures                       # list every workflow
    bfs-figures figure-4              # rebuild Figure 4
    bfs-figures figure-4 A C          # rebuild only panels A and C
    bfs-figures run-all-main-figures  # rebuild the lot
"""

__version__ = "0.1.0"
