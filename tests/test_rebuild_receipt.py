"""figures/BUILD.json must name every source and output by its Git object id."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_rebuild():
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location("rebuild_script", SCRIPTS / "rebuild.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(SCRIPTS))
    return module


def test_record_build_lists_git_object_ids_of_sources_and_outputs(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    source = tmp_path / "src/code.py"
    source.parent.mkdir()
    source.write_text("print(1)\n")
    figures = tmp_path / "figures"
    (figures / "preview").mkdir(parents=True)
    (figures / "figure_1.pdf").write_bytes(b"%PDF-1.7 fixture")
    (figures / "preview/figure_1.png").write_bytes(b"png fixture")
    (figures / "BUILD.json").write_text("{}")  # a previous receipt is not an output

    load_rebuild().record_build(tmp_path, "figures", [source])

    receipt = json.loads((figures / "BUILD.json").read_text())
    expected = {
        path: subprocess.check_output(
            ["git", "-C", str(tmp_path), "hash-object", f"--path={path}", str(tmp_path / path)],
            text=True,
        ).strip()
        for path in ("src/code.py", "figures/figure_1.pdf", "figures/preview/figure_1.png")
    }
    assert receipt["sources"] == {"src/code.py": expected["src/code.py"]}
    assert receipt["outputs"] == {k: v for k, v in expected.items() if k.startswith("figures/")}
