"""Check finished journal figures against CRM export specifications.

#testing

Run `bfs-figures check-figure-spec` for the newest build, or add `published`
for the files in figures/. Checks all seven main and fourteen supplementary figures
and the graphical abstract. Enlarged unnumbered review companions are reported
separately and never certified as journal submission pages. PDF semantics,
scientific claims, scale calibration and legend correspondence also need review.
"""

from __future__ import annotations

import json

from bfs_figures.library.pdf_spec import check_pdf_spec
from bfs_figures.settings.figures import PAGE_COUNTS
from bfs_figures.settings.panels import repo_root


def main(include_panels: list[str] | None = None) -> str:
    args = include_panels or []
    if args not in ([], ["published"]):
        raise ValueError("Use check-figure-spec [published]")
    root = repo_root()
    published = bool(args)
    folder = root / "figures" if published else max((root / "results").glob("2*"))
    names = [
        *[f"figure_{i}" for i in range(1, 8)],
        *[f"supp_figure_{i}" for i in range(1, 15)],
        "graphical_abstract",
    ]
    reports, errors = [], []
    for name in names:
        path = folder / f"{name}.pdf" if published else folder / name / f"{name}.pdf"
        if not path.is_file():
            errors.append(f"Missing required figure: {path}")
            continue
        page_count = PAGE_COUNTS.get(name, 1)
        result = check_pdf_spec(
            path,
            graphical_abstract=name == "graphical_abstract",
            profile="production" if page_count > 1 else "initial",
            expected_pages=page_count,
        )
        if page_count > 1:
            result["submission_pages"] = []
            for index in range(1, page_count + 1):
                page_path = path.with_name(f"{name}_page{index}.pdf")
                page_result = check_pdf_spec(page_path)
                result["submission_pages"].append(page_result)
                result["errors"].extend(f"Page {index}: {e}" for e in page_result["errors"])
        reports.append(result)
        errors.extend(f"{name}: {item}" for item in result["errors"])
        if name == "graphical_abstract":
            from bfs_figures.library.pdf_spec import require_abstract_tiff

            try:
                result["tiff"] = require_abstract_tiff(path.with_suffix(".tif"))
            except (ValueError, FileNotFoundError) as error:
                errors.append(str(error))
    report_file = root / "results" / ("published_crm_spec.json" if published else "crm_spec.json")
    report_file.write_text(json.dumps({"figures": reports, "errors": errors}, indent=2))
    if errors:
        raise SystemExit("\n".join(errors))
    return (
        f"{len(reports)} journal figures pass CRM export checks; evidence: {report_file}. "
        "Enlarged review companions are not submission figures."
    )
