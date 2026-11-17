"""Copy the newest build into `figures/`, with PNG previews for browsing.

`results/` is a dated, gitignored scratch area -- one directory per build, so
nothing overwrites yesterday's work. That is right for iterating and wrong for
sharing: a co-author or reviewer opening the repository should be able to see the
figures without installing anything or running a build.

So the assembled outputs are promoted here into a committed `figures/` directory:
the PDF and Illustrator files that go to the journal, plus a PNG preview of each,
because GitHub renders PNGs inline and does not render PDFs. Per-panel
intermediates stay behind; only assembled pages are promoted.

#production #publish

## Example usage

```bash
bfs-figures publish-figures           # submission checks for every figure
bfs-figures publish-figures figure-2  # update one complete figure, preserve others
```
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from bfs_figures.cli import discover_workflows
from bfs_figures.library.provenance import _sha256, public_input_path
from bfs_figures.settings.figures import PAGE_COUNTS
from bfs_figures.settings.panels import repo_root

PUBLISHED = repo_root() / "figures"
PREVIEW_WIDTH = 1400
REVIEW_COMPANIONS = frozenset({"figure_3_montage", "figure_4_montage", "membrane_perimeter_review"})
FIGURE_6_STATUS = "figure_6_draft_status.json"
"""Unnumbered companions: published with the set, checked with the review profile."""
"""Wide enough to read a panel label on GitHub, small enough to commit."""


def _newest_build() -> Path:
    results = repo_root() / "results"
    dated = sorted((p for p in results.glob("2*") if p.is_dir()), reverse=True)
    if not dated:
        raise SystemExit("no build to publish; run the figure workflows first")
    return dated[0]


def _render_preview(pdf: Path, target: Path) -> None:
    import pypdfium2 as pdfium

    with pdfium.PdfDocument(pdf) as document:
        from PIL import Image

        images = []
        for index in range(len(document)):
            page = document[index]
            scale = PREVIEW_WIDTH / page.get_width()
            images.append(page.render(scale=scale).to_pil().convert("RGB"))
            page.close()
        gap = 24
        image = Image.new(
            "RGB", (PREVIEW_WIDTH, sum(p.height for p in images) + gap * (len(images) - 1)), "white"
        )
        y = 0
        for rendered in images:
            image.paste(rendered, (0, y))
            y += rendered.height + gap
        image.save(target, format="PNG", optimize=True)


def _append_provenance(build: Path, selected: set[str] | None = None) -> dict[str, int]:
    """Append each figure's build record to its versioned history.

    A version is cut only when the output actually changes. Rebuilding a figure
    that comes out byte-identical adds nothing, so the history records changes
    rather than builds, and a version number identifies a specific figure that
    can be rolled back to.
    """
    import json

    history_dir = PUBLISHED / "provenance"
    history_dir.mkdir(parents=True, exist_ok=True)
    versions: dict[str, int] = {}
    dirty: list[str] = []

    for record_path in sorted(build.glob("*/provenance.json")):
        if selected is not None and record_path.parent.name not in selected:
            continue
        record = json.loads(record_path.read_text(encoding="utf-8"))
        figure = record["figure"]
        history_path = history_dir / f"{figure}.json"
        history = (
            json.loads(history_path.read_text(encoding="utf-8"))
            if history_path.exists()
            else {"figure": figure, "versions": []}
        )
        # Scrub machine-specific input locations without dropping any versions or hashes.
        for version in [*history["versions"], record]:
            version.get("bfs", {}).pop("checkout", None)
            for entry in version.get("inputs", []):
                entry["path"] = public_input_path(entry["path"], entry["sha256"])

        if record["figure_repo"]["dirty"]:
            dirty.append(figure)
        fingerprint = {ext: out["sha256"] for ext, out in record["outputs"].items()}
        previous = history["versions"][-1] if history["versions"] else None
        if (
            previous
            and {ext: out["sha256"] for ext, out in previous["outputs"].items()} == fingerprint
        ):
            versions[figure] = previous["version"]
            history_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
            continue

        record["version"] = (previous["version"] + 1) if previous else 1
        history["versions"].append(record)
        history_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        versions[figure] = record["version"]

    if dirty:
        print(
            "warning: "
            + ", ".join(sorted(dirty))
            + " were built from an uncommitted tree, so the commit recorded for them does not "
            "fully describe the code that drew them. Commit and republish before relying on "
            "these records."
        )
    _write_provenance_summary(history_dir)
    return versions


def _write_provenance_summary(history_dir: Path) -> None:
    """A readable table of the current version of every figure."""
    import json

    rows = []
    for path in sorted(history_dir.glob("*.json")):
        history = json.loads(path.read_text(encoding="utf-8"))
        if not history["versions"]:
            continue
        latest = history["versions"][-1]
        data = ", ".join(sorted({m["manifest"] for m in latest["primary_data"]})) or "—"
        rows.append(
            "| {figure} | v{version} | {built} | `{commit}`{dirty} | {bfs} | {data} |".format(
                figure=latest["figure"],
                version=latest["version"],
                built=latest["built_at"][:10],
                commit=latest["figure_repo"]["commit"],
                dirty=" (dirty)" if latest["figure_repo"]["dirty"] else "",
                bfs=latest["bfs"]["version"] or "—",
                data=data,
            )
        )

    (PUBLISHED / "PROVENANCE.md").write_text(
        "# Figure provenance\n\n"
        "Written by `bfs-figures publish-figures`. Every figure carries a record of what it was\n"
        "built from: the tables it read and their checksums, the commit of this repository that\n"
        "drew it, the release of BFS2 that produced the data, and where the primary data sits on\n"
        "the acquisition drive.\n\n"
        "A version is cut only when a figure's output actually changes, so these numbers track\n"
        "changes rather than rebuilds. Full history, including every input checksum, is in\n"
        "`provenance/<figure>.json`.\n\n"
        "| Figure | Version | Built | Figure repo | BFS2 | Data |\n"
        "| --- | --- | --- | --- | --- | --- |\n" + "\n".join(rows) + "\n",
        encoding="utf-8",
    )


def _split_docstring(doc: str) -> tuple[str, str, str]:
    """Return (title, panel table, legend) from a figure workflow's docstring.

    The docstring is the single source for all three: a figure's caption cannot
    drift from the code that draws it if there is only one copy of it.
    """
    title, _, rest = doc.partition("\n")
    title = title.replace("**", "").strip()
    if "\n\n" in rest and not rest.lstrip().startswith(("#", "|")):
        continued, _, rest = rest.lstrip().partition("\n\n")
        if not continued.lstrip().startswith(("#", "|")):
            title = f"{title} {continued.strip()}".strip()

    table = ""
    if "| Panel |" in rest:
        block = rest[rest.index("| Panel |") :]
        table = "\n".join(line for line in block.splitlines() if line.startswith("|"))

    legend = ""
    for heading in ("## Draft legend", "## Legend"):
        if heading in rest:
            legend = rest.split(heading, 1)[1]
            legend = legend.split("## Example usage")[0].strip()
            break
    return title, table, legend


def _validate_legends(selected: set[str]) -> None:
    """Reject missing figure captions before replacing published artwork."""
    workflows = discover_workflows()
    for stem in sorted(selected - {"graphical_abstract"}):
        workflow = workflows[stem.replace("_", "-")]
        title, _, legend = _split_docstring(workflow.docstring)
        if not legend or "\n" in title:
            raise ValueError(
                f"Missing or malformed legend for {stem}; add a ## Legend section. "
                "Published files were preserved."
            )


def _write_legends(build: Path) -> dict[str, tuple[str, str, str]]:
    """Emit figures/LEGENDS.md and return the parsed docstrings by workflow name."""
    workflows = discover_workflows()
    parsed: dict[str, tuple[str, str, str]] = {}
    for name, workflow in workflows.items():
        if workflow.group != "figures":
            continue
        stem = name.replace("-", "_")
        if not (PUBLISHED / f"{stem}.pdf").is_file():
            continue
        parsed[name] = _split_docstring(workflow.docstring)

    def order(item):
        name = item[0]
        return (name.startswith("supp"), "graphical" in name, name)

    lines = [
        "# Figure legends",
        "",
        "Every legend below is the docstring of the workflow that draws the figure, extracted by",
        "`bfs-figures publish-figures`. There is one copy of each legend and it lives"
        " beside the code,",
        "so a legend cannot drift from the panels it describes. To read one at the terminal:",
        "",
        "```bash",
        "bfs-figures figure-3 --help",
        "```",
        "",
    ]
    for name, (title, table, legend) in sorted(parsed.items(), key=order):
        lines += [f"## {title}", ""]
        if (PUBLISHED / "preview" / f"{name.replace('-', '_')}.png").exists():
            lines += [
                f'<img src="preview/{name.replace("-", "_")}.png" width="100%">',
                "",
            ]
        if table:
            lines += [table, ""]
        if legend:
            lines += [legend, ""]
        lines += [
            f"Rebuild with `bfs-figures {name}`. "
            f"Files: [`{name.replace('-', '_')}.pdf`]({name.replace('-', '_')}.pdf).",
            "",
            "---",
            "",
        ]
    (PUBLISHED / "LEGENDS.md").write_text("\n".join(lines), encoding="utf-8")
    return parsed


def _validate_outputs(build: Path, selected: set[str] | None = None) -> None:
    """Reject missing, escaped or modified declared artifacts before publication."""
    import json

    for record_path in sorted(build.glob("*/provenance.json")):
        if selected is not None and record_path.parent.name not in selected:
            continue
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record.get("complete_figure") is False:
            raise ValueError(
                f"Partial-panel preview cannot be published: {record_path.parent.name}"
            )
        for output in record["outputs"].values():
            name = output["name"]
            path = record_path.parent / name
            if Path(name).name != name or not path.resolve().is_relative_to(
                record_path.parent.resolve()
            ):
                raise ValueError(f"Output path escapes its build directory: {name}")
            if not path.is_file() or _sha256(path) != output["sha256"]:
                raise ValueError(f"Missing or changed output; rebuild before publishing: {path}")


def main(include_panels: list[str] | None = None) -> str:
    """Publish all figures, or named complete figures, without deleting review history."""
    build = _newest_build()
    # A partial preview must not erase the previously published complete set.
    required = [
        *[f"figure_{n}" for n in range(1, 8)],
        *[f"supp_figure_{n}" for n in range(1, 15)],
        "graphical_abstract",
    ]
    if include_panels:
        requested = {name.replace("-", "_") for name in include_panels}
        allowed = set(required) | REVIEW_COMPANIONS
        if requested - allowed:
            raise SystemExit(f"Unknown figure(s): {sorted(requested - allowed)}")
        required = sorted(requested)
    else:
        required += sorted(REVIEW_COMPANIONS)
    selected = set(required)
    missing = [
        name
        for name in required
        if not (build / name / f"{name}.pdf").is_file()
        or not (build / name / "provenance.json").is_file()
    ]
    tables = repo_root() / "results" / "supp_tables"
    missing += [
        name
        for name in ("supplementary_tables.md", "supplementary_tables.xlsx")
        if not include_panels and not (tables / name).is_file()
    ]
    if missing:
        raise SystemExit(
            "Incomplete build; published files were preserved. Run "
            "`uv run python scripts/rebuild.py`. Missing: " + ", ".join(missing)
        )
    _validate_outputs(build, selected)
    _validate_legends(selected)
    from bfs_figures.library.pdf_spec import require_pdf_spec
    from bfs_figures.workflows.testing.check_figure_layout import check_pdf

    for stem in sorted(selected):
        path = build / stem / f"{stem}.pdf"
        page_count = PAGE_COUNTS.get(stem, 1)
        profile = (
            "review"
            if stem in REVIEW_COMPANIONS
            else ("production" if page_count > 1 else "initial")
        )
        require_pdf_spec(
            path,
            profile=profile,
            graphical_abstract=stem == "graphical_abstract",
            expected_pages=page_count,
        )
        # Multipage review bundles retain individual <=3 MB submission pages.
        for index in range(1, page_count + 1) if page_count > 1 else ():
            require_pdf_spec(path.with_name(f"{stem}_page{index}.pdf"))
        if stem == "graphical_abstract":
            from bfs_figures.library.pdf_spec import require_abstract_tiff

            require_abstract_tiff(path.with_suffix(".tif"))
        failures, _ = check_pdf(path)
        if failures:
            raise ValueError(f"Layout failure for {stem}: " + "; ".join(failures))
        if stem == "figure_6":
            import json

            from bfs_figures.library.organoid_draft import status_report

            # Figure 6 was long published as a draft that failed these checks. Its status
            # record is rewritten from the page that just passed them, so it cannot go stale.
            (path.parent / FIGURE_6_STATUS).write_text(
                json.dumps(status_report(path), indent=2) + "\n", encoding="utf-8"
            )
    preview_dir = PUBLISHED / "preview"
    # Render everything selected before replacing any published files. Prior
    # review folders, other figures and append-only histories remain untouched.
    preview_dir.mkdir(parents=True, exist_ok=True)
    published: list[str] = []
    with tempfile.TemporaryDirectory(dir=build, prefix="publish-") as staging:
        stage = Path(staging)
        for stem in sorted(selected):
            source_dir = build / stem
            for suffix in (
                ".pdf",
                ".ai",
                ".tif",
                ".svg",
                "_page2.svg",
                "_page3.svg",
                "_page4.svg",
                "_page1.pdf",
                "_page2.pdf",
                "_page3.pdf",
                "_page4.pdf",
            ):
                source = source_dir / f"{stem}{suffix}"
                if source.is_file():
                    shutil.copy2(source, stage / source.name)
            if stem == "figure_6":
                shutil.copy2(source_dir / FIGURE_6_STATUS, stage)
            _render_preview(source_dir / f"{stem}.pdf", stage / f"{stem}.png")
        for source in sorted(stage.iterdir()):
            target = (preview_dir if source.suffix == ".png" else PUBLISHED) / source.name
            replacement = target.with_suffix(target.suffix + ".tmp")
            shutil.copy2(source, replacement)
            replacement.replace(target)
            published.append(source.name)

    tables = repo_root() / "results" / "supp_tables"
    if not include_panels and tables.is_dir():
        for item in sorted(tables.iterdir()):
            shutil.copy2(item, PUBLISHED / item.name)
            published.append(item.name)

    _write_legends(build)
    versions = _append_provenance(build, selected)

    (PUBLISHED / "README.md").write_text(
        "# Built figures\n\n"
        "Generated by `bfs-figures publish-figures` from the newest build under `results/`.\n"
        "Do not edit these by hand -- edit the workflow that draws the figure and republish.\n\n"
        "`.pdf` goes to the journal, `.ai` opens in Illustrator, `preview/*.png` is for\n"
        "browsing on GitHub. Per-panel intermediates are not promoted.\n\n"
        "Every numbered figure and the graphical abstract pass the CRM initial-submission\n"
        "export checks; publishing stops on one that does not. Figure 6 is drawn from its\n"
        "frozen, checksum-verified organoid tables, and `figure_6_draft_status.json` records\n"
        "the checks its published page passed. Unnumbered `*_montage` files are explicitly\n"
        "enlarged review companions, not journal submission pages. Their publication\n"
        "checks retain typography, strokes, fonts and resolution but allow a larger canvas.\n\n"
        "**Legends for every figure are in [`LEGENDS.md`](LEGENDS.md)**, extracted from the\n"
        "docstring of the workflow that draws each one.\n",
        encoding="utf-8",
    )

    size_mb = sum(f.stat().st_size for f in PUBLISHED.rglob("*")) / 1e6
    latest = max(versions.values()) if versions else 0
    return (
        f"published {len(published)} files ({size_mb:.1f} MB) from {build.name} into figures/; "
        f"{len(versions)} figure(s) carry a provenance version, highest v{latest}"
    )


if __name__ == "__main__":
    print(main())
