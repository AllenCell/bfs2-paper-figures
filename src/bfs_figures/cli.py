"""Command-line entry point, with workflows discovered rather than registered.

Every ``.py`` under :mod:`bfs_figures.workflows` that defines ``main()`` becomes a
command; its filename becomes the command name (``figure_4.py`` -> ``figure-4``)
and its module docstring becomes the help text. There is no registry file, so a
new figure cannot be added and then forgotten.

The docstring is also where the figure's caption lives. It carries ``#tags`` that
drive filtering and preflight checks -- ``#main-figure``, ``#supp-figure``,
``#gpu``, ``#slow`` -- read straight out of the prose::

    bfs-figures                       # list everything
    bfs-figures -t                    # list the tags in use
    bfs-figures -f main-figure        # list one tag's workflows
    bfs-figures figure-4              # rebuild Figure 4
    bfs-figures figure-4 A C          # rebuild only panels A and C
    bfs-figures run-all-main-figures  # rebuild every main figure
"""

from __future__ import annotations

import argparse
import ast
import importlib
import re
import sys
from dataclasses import dataclass
from pathlib import Path

__all__ = ["discover_workflows", "main"]

WORKFLOW_GROUPS: dict[str, str] = {
    "figures": "Figure workflows",
    "production": "Production workflows (re-analysis; regenerate the tidy CSVs)",
    "testing": "Testing workflows",
}

TAG_PATTERN = re.compile(r"#([a-z0-9][a-z0-9\-]*)")


@dataclass(frozen=True)
class Workflow:
    """One discovered workflow module."""

    name: str
    module: str
    group: str
    docstring: str

    @property
    def summary(self) -> str:
        """The docstring's first non-empty line, for the listing."""
        for line in self.docstring.splitlines():
            if line.strip():
                return line.strip().rstrip(".")
        return "(no description)"

    @property
    def tags(self) -> set[str]:
        return set(TAG_PATTERN.findall(self.docstring))


def _workflows_dir() -> Path:
    return Path(__file__).resolve().parent / "workflows"


def discover_workflows() -> dict[str, Workflow]:
    """Find every workflow module, without importing any of them.

    Discovery reads each file with :mod:`ast` rather than importing it, so
    listing the workflows never triggers a heavy import -- matplotlib, torch and
    the rest stay unloaded until a workflow is actually run.
    """
    found: dict[str, Workflow] = {}
    for group in WORKFLOW_GROUPS:
        directory = _workflows_dir() / group
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.py")):
            if path.stem.startswith("_"):
                continue
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"))
            except SyntaxError as exc:  # a broken workflow must not hide the rest
                print(f"warning: cannot parse {path.name}: {exc}", file=sys.stderr)
                continue
            has_main = any(
                isinstance(node, ast.FunctionDef) and node.name == "main" for node in tree.body
            )
            if not has_main:
                print(
                    f"warning: {path.name} defines no main(), so it is not a workflow",
                    file=sys.stderr,
                )
                continue
            name = path.stem.replace("_", "-")
            found[name] = Workflow(
                name=name,
                module=f"bfs_figures.workflows.{group}.{path.stem}",
                group=group,
                docstring=ast.get_docstring(tree) or "",
            )
    return found


def _preflight(workflow: Workflow) -> None:
    """Warn about a workflow's environmental requirements before it runs."""
    tags = workflow.tags
    if "gpu" in tags:
        print(f"note: {workflow.name} is faster with a GPU; pass --gpu to expose one.")
    if "vast" in tags:
        from bfs_figures.library.data_locations import MOUNT_ENV, archive_path

        if not archive_path("").is_dir():
            raise SystemExit(
                f"{workflow.name} reads primary data from the VAST paper archive, which is not "
                f"at {archive_path('')}; mount \\\\allen\\aics\\bfs and set {MOUNT_ENV}."
            )
    if "slow" in tags:
        print(f"note: {workflow.name} is slow; --demo-mode reduces its scope.")


def _print_listing(workflows: dict[str, Workflow], tag_filter: str | None) -> None:
    selected = {
        name: wf for name, wf in workflows.items() if tag_filter is None or tag_filter in wf.tags
    }
    if not selected:
        if tag_filter is None:
            print("No workflows found under bfs_figures/workflows/.")
        else:
            print(f"No workflows tagged #{tag_filter}.")
        return

    width = max(len(name) for name in selected)
    for group, title in WORKFLOW_GROUPS.items():
        in_group = [wf for wf in selected.values() if wf.group == group]
        if not in_group:
            continue
        print(f"\n{title}")
        print("-" * len(title))
        for wf in in_group:
            print(f"  {wf.name:<{width}}  {wf.summary}")
    print("\nRun `bfs-figures <name> --help` for a figure's caption and panel table.")


def _print_workflow_help(workflow: Workflow) -> None:
    """Print a workflow's own docstring: its caption, panel table and legend."""
    print(f"{workflow.name}\n{'=' * len(workflow.name)}\n")
    print(workflow.docstring.strip())
    print(f"\n(module: {workflow.module})")


def main(argv: list[str] | None = None) -> int:
    workflows = discover_workflows()

    # `bfs-figures figure-3 --help` must show Figure 3's legend, not argparse's
    # usage. argparse would intercept -h before the workflow is ever resolved, so
    # the case is handled before the parser sees it.
    args_in = list(sys.argv[1:] if argv is None else argv)
    if args_in and args_in[0] in workflows and {"-h", "--help"} & set(args_in):
        _print_workflow_help(workflows[args_in[0]])
        return 0

    parser = argparse.ArgumentParser(
        prog="bfs-figures",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("workflow", nargs="?", help="workflow to run; omit to list all")
    parser.add_argument(
        "panels",
        nargs="*",
        help="panel letters to rebuild (default: all of them)",
    )
    parser.add_argument("-t", "--tags", action="store_true", help="list the tags in use")
    parser.add_argument("-f", "--filter", metavar="TAG", help="list workflows with TAG")
    parser.add_argument("--gpu", action="store_true", help="make GPUs visible")
    parser.add_argument(
        "-d",
        "--demo-mode",
        action="store_true",
        help="reduce scope so the workflow runs quickly for review",
    )
    args = parser.parse_args(argv)

    if args.tags:
        all_tags = sorted({tag for wf in workflows.values() for tag in wf.tags})
        print("\n".join(f"#{tag}" for tag in all_tags) or "(no tags in use)")
        return 0

    if args.workflow is None:
        _print_listing(workflows, args.filter)
        return 0

    if args.workflow not in workflows:
        close = [n for n in workflows if args.workflow in n]
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        print(f"Unknown workflow {args.workflow!r}.{hint}", file=sys.stderr)
        print("Run `bfs-figures` to list them.", file=sys.stderr)
        return 2

    workflow = workflows[args.workflow]
    _preflight(workflow)

    module = importlib.import_module(workflow.module)
    kwargs: dict[str, object] = {}
    if args.panels:
        kwargs["include_panels"] = args.panels
    if args.demo_mode:
        kwargs["demo_mode"] = True
    if args.gpu:
        kwargs["use_gpu"] = True

    # Pass only what this workflow's main() actually accepts, so a simple
    # workflow need not carry parameters it has no use for.
    import inspect

    accepted = inspect.signature(module.main).parameters
    result = module.main(**{k: v for k, v in kwargs.items() if k in accepted})
    if result:
        print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
