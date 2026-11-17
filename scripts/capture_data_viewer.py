"""Capture the Figure S12 screenshots from BFS2's Data Viewer running on released data.

The Data Viewer is a Plotly Dash application (``bfs2.ui.dashboard``). This script starts
it the way BFS2 does, ``python -m bfs2.ui.dashboard.launch --project-root <project>``, on
the project that ``scripts/build_data_viewer_project.py`` lays out from the released
Figure 5 tracks. Without ``pywebview`` the launcher serves the same application on
localhost, and a headless Chromium driven by Playwright opens it, performs the actions a
user would (clicks, typing, a box selection, window resizes) and takes screenshots. No
BFS2 source is changed, and nothing is injected into the page: JavaScript is used only to
read positions, text and type sizes, and to scroll.

Run it from an environment that has BFS2's Data Viewer dependencies and Playwright, not
this repository's environment (the versions are BFS2's own locked ones)::

    uv venv <viewer env> --python 3.13
    uv pip install --python <viewer env>/bin/python dash==4.5.0 \
        dash-ag-grid==35.3.0 dash-dynamic-grid-layout==0.1.3 dash-iconify==0.1.2 \
        dash-mantine-components==2.8.1 duckdb==2.0.0 flask==3.1.3 kaleido==1.5.0 \
        numpy==2.5.4 pandas==3.1.1 plotly==7.1.0 pyarrow==26.0.1 scipy==1.18.1 \
        werkzeug==3.1.9 dask==2026.8.0 tifffile==2026.11.8 playwright pillow
    <viewer env>/bin/python -m playwright install chromium
    uv run python scripts/build_data_viewer_project.py <scratch>/project
    <viewer env>/bin/python scripts/capture_data_viewer.py \
        --bfs "$BFS_REPO" \
        --project <scratch>/project \
        --out data/data_viewer_screenshots_2026-11-12 --date 2026-11-12

BFS2 itself is not installed: its checkout goes on ``PYTHONPATH``, so the GPU stack
(torch, CuPy, TensorRT) and napari are never imported. ``dask`` and ``tifffile`` are there
because the lineage reader the viewer calls sits in a module that imports them. On a
machine without Chromium's system libraries (this one lacked libnss3, libnspr4 and
libasound2 and had no root access), install them into a conda prefix and put its ``lib``
on ``LD_LIBRARY_PATH``: ``mamba create -p <prefix> -c conda-forge nss nspr alsa-lib``.

Each panel is a rectangle cut from a full frame at the frame's device pixel ratio, with no
resampling or retouching. The frames go to ``--frames`` and are scratch (their header
shows local paths); the crops and ``receipt.json`` are what the repository keeps. The
receipt records, per crop, the frame and box it was cut from, the actions that led to it,
the smallest type inside it and the values read from the page, which
``tests/test_supp_figure_12.py`` recomputes from the released tracks.

The viewer's smallest type sets how wide a crop may be: 9 px lineage labels need 0.274 mm
per CSS pixel to print at 7 pt, 11 px badges and fit annotations 0.224 mm and 12 px labels
0.206 mm. A whole window therefore cannot be shown at 174 mm, and each panel is the
informative part of a window sized so that its type is legal.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
from importlib import metadata
from pathlib import Path

SETUP_WINDOW = (1700, 1000)
"""Window used while clicking through the setup: wide enough that the header does not wrap."""
RAIL_PX = 330
"""The rail's "Narrow" width."""
MAIN_WINDOW = RAIL_PX + 874
"""Window width for panels A, C and E: the widest at which the KPI row is 7 pt at 174 mm."""
FAMILY_CELL = 147
"""Lineage node clicked for panels B to D: the daughter of track 11 shown in Figure 1C."""
FAMILY = [11, 147, 472, 475]
"""What "Parent → daughters" selects for that node: its mother, itself and its daughters."""
FIT_HOURS = (9.0, 23.5)
"""Left and right edge of the box selection, in hours on the chart's X axis."""
MIN_TEXT_MM = 7 * 25.4 / 72
TABLE_NARROWED = {"scene_key": 60, "predicted_class": 70}
"""Table columns narrowed by dragging their right edge left by this many pixels."""
TABLE_ROW_PX = 42
TABLE_FIRST_ROW = 2
"""Rows scrolled past, so the table shows the last frames of track 11 and the first of 147."""
TABLE_ROWS = 6
PACKAGES = (
    "dash",
    "dash-ag-grid",
    "dash-dynamic-grid-layout",
    "dash-iconify",
    "dash-mantine-components",
    "duckdb",
    "pandas",
    "plotly",
    "playwright",
)

RECT_JS = """(selector) => { const e = document.querySelector(selector); if (!e) return null;
  const r = e.getBoundingClientRect(); return [r.x, r.y, r.right, r.bottom]; }"""
TEXT_JS = """(box) => { const out = [];
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) { const node = walker.currentNode;
    const text = node.textContent.trim(); if (!text) continue;
    const element = node.parentElement; const style = getComputedStyle(element);
    if (style.visibility === 'hidden' || style.display === 'none') continue;
    const range = document.createRange(); range.selectNodeContents(node);
    const r = range.getBoundingClientRect(); if (!r.width || !r.height) continue;
    if (r.right <= box[0] || r.x >= box[2] || r.bottom <= box[1] || r.y >= box[3]) continue;
    // skip text scrolled out of its panel or covered: the element under its centre must
    // belong to the same plot (Plotly text ignores the pointer) or to the text's element
    const x = Math.min(Math.max((r.x + r.right) / 2, box[0]), box[2] - 1);
    const y = Math.min(Math.max((r.y + r.bottom) / 2, box[1]), box[3] - 1);
    const top = document.elementFromPoint(x, y);
    const owner = element.closest('.js-plotly-plot') || element;
    if (!top || !owner.contains(top)) continue;
    out.push([parseFloat(style.fontSize), text.slice(0, 60)]); }
  return out; }"""
NODE_JS = """(track) => { const gd = document.querySelector('#dv-lineage .js-plotly-plot');
  const layout = gd._fullLayout;
  for (const trace of gd.data) {
    if (!trace.customdata || !(trace.mode || '').includes('markers')) continue;
    for (let i = 0; i < trace.customdata.length; i++) { const row = trace.customdata[i];
      if ((Array.isArray(row) ? row[0] : row) === track) return {
        x: layout.xaxis.l2p(trace.x[i]) + layout.xaxis._offset,
        y: layout.yaxis.l2p(trace.y[i]) + layout.yaxis._offset }; } }
  return null; }"""
AXES_JS = """() => { const gd = document.querySelector('#dv-chart .js-plotly-plot');
  const layout = gd._fullLayout; const r = gd.getBoundingClientRect();
  return {x0: r.x + layout.xaxis._offset, y0: r.y + layout.yaxis._offset,
    width: layout.xaxis._length, height: layout.yaxis._length, x_range: layout.xaxis.range,
    x_title: layout.xaxis.title.text, y_title: layout.yaxis.title.text,
    traces: gd.data.filter(t => t.customdata).map(t => t.name),
    annotations: (gd.layout.annotations || []).map(a => a.text)}; }"""
HIGHLIGHT_JS = """() => { const gd = document.querySelector('#dv-lineage .js-plotly-plot');
  const out = {shown: 0, colours: {}};
  for (const trace of gd.data) {
    if (!trace.customdata || !(trace.mode || '').includes('text')) continue;
    const colour = trace.marker.color;
    trace.customdata.forEach((row, i) => { out.shown += 1;
      const key = Array.isArray(colour) ? colour[i] : colour;
      (out.colours[key] = out.colours[key] || []).push(Array.isArray(row) ? row[0] : row); }); }
  const counts = Object.entries(out.colours).sort((a, b) => a[1].length - b[1].length);
  return {nodes: out.shown, highlight_colour: counts[0][0], highlighted: counts[0][1]}; }"""
SELECTED_JS = """() => { const gd = document.querySelector('#dv-chart .js-plotly-plot');
  const out = [];
  for (const trace of gd.data) { if (!trace.selectedpoints || !trace.customdata) continue;
    for (const i of trace.selectedpoints) out.push([trace.customdata[i][0],
      trace.customdata[i][1], trace.x[i], trace.y[i]]); }
  return out; }"""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(directory: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(directory), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def start_viewer(bfs: Path, project: Path, port: int, log: Path) -> tuple[subprocess.Popen, list]:
    """Start BFS2's own launcher; it serves on localhost when no window backend exists."""
    command = [
        sys.executable,
        "-m",
        "bfs2.ui.dashboard.launch",
        "--project-root",
        str(project),
        "--session-id",
        "figure-s12",
        "--port",
        str(port),
    ]
    env = {**os.environ, "PYTHONPATH": str(bfs)}
    process = subprocess.Popen(command, env=env, stdout=log.open("w"), stderr=subprocess.STDOUT)
    for _ in range(120):
        time.sleep(0.5)
        if process.poll() is not None:
            raise RuntimeError(f"The Data Viewer exited; see {log}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2):
                return process, command
        except OSError:
            continue
    process.kill()
    raise RuntimeError("The Data Viewer did not start serving")


class Session:
    """One browser window on the running viewer, and the crops cut from its frames."""

    def __init__(self, page, ratio: int, frames: Path, out: Path) -> None:
        self.page, self.ratio, self.frames, self.out = page, ratio, frames, out
        self.actions: list[str] = []
        self.panels: dict[str, dict] = {}

    def note(self, action: str) -> None:
        self.actions.append(action)

    def wait(self, ms: int = 2500) -> None:
        self.page.wait_for_timeout(ms)

    def rect(self, selector: str) -> list[float]:
        box = self.page.evaluate(RECT_JS, selector)
        if box is None:
            raise RuntimeError(f"No element matches {selector}")
        return box

    def pick(self, control: str, option: str, label: str) -> None:
        """Choose an option of one of the rail's dropdowns."""
        self.page.locator(control).scroll_into_view_if_needed()
        self.page.locator(control).click()
        self.wait(600)
        self.page.get_by_role("option", name=option, exact=True).click()
        self.wait()
        self.note(f"{label}: chose {option}")

    def tracks(self) -> list[int]:
        """Track ids shown as pills in the rail's Tracks field."""
        labels = self.page.evaluate(
            "() => [...document.querySelectorAll('#dv-navbar .mantine-Pill-label')]"
            ".map(e => e.textContent)"
        )
        return sorted({int(t) for t in labels if t.isdigit()})

    def open(self, url: str) -> None:
        """Load the viewer and make the settings every frame shares."""
        page = self.page
        page.set_viewport_size({"width": SETUP_WINDOW[0], "height": SETUP_WINDOW[1]})
        page.goto(url)
        page.wait_for_selector("#dv-chart .main-svg")
        self.wait(6000)
        self.note(f"opened the viewer in a {SETUP_WINDOW[0]} x {SETUP_WINDOW[1]} px window")
        page.locator("#dv-color-scheme-toggle").click(force=True)
        self.note("header: switched the theme toggle to light")
        interval = page.locator("#dv-interval-min").input_value()
        if float(interval) != 5.0:
            raise RuntimeError(f"The viewer read {interval} min per frame from the project, not 5")
        page.locator("#dv-x-units").scroll_into_view_if_needed()
        page.locator("#dv-x-units").get_by_text("Hours").click()
        self.note("rail, X units (timepoint): chose Hours (interval 5 min, read from the project)")
        self.wait()
        self.pick("#dv-color", "track_id", "rail, Color by")
        page.locator("#dv-navbar-width").get_by_text("Narrow").click()
        self.note("rail, Rail width: chose Narrow")
        self.wait(1500)

    def frame_window(self, width: int, height: int) -> None:
        """Size the window for a frame.

        The grid fits its rows to the window height when Even split is pressed, and that
        button is covered by the wrapped header below about 1500 px, so the height is set
        first in a wide window and only the width changes afterwards. The default view
        has three panels, so the split puts the main chart beside the lineage panel and
        the second line chart below them.
        """
        self.resize(SETUP_WINDOW[0], height)
        self.page.locator("#dv-even-split").click()
        self.note("grid: pressed Even split")
        self.wait(3000)
        self.resize(width, height)

    def resize(self, width: int, height: int) -> None:
        self.page.set_viewport_size({"width": width, "height": height})
        self.note(f"window: resized to {width} x {height} px")
        self.wait(3500)

    def click_lineage(self, track: int, expect: list[int]) -> None:
        """Click one node of the lineage tree and confirm the group the viewer loaded."""
        page = self.page
        for _ in range(4):
            self.wait(1500)
            node = page.evaluate(NODE_JS, track)
            if node is None:
                raise RuntimeError(f"Track {track} is not a node of the lineage tree")
            page.evaluate(
                "(n) => { const box = document.querySelector('#dv-lineage').parentElement;"
                " box.scrollLeft = Math.max(0, n.x - box.clientWidth / 2);"
                " box.scrollTop = Math.max(0, n.y - box.clientHeight / 2); }",
                node,
            )
            self.wait(700)
            left, top, _, _ = self.rect("#dv-lineage")
            page.mouse.move(left + node["x"], top + node["y"])
            self.wait(300)
            page.mouse.click(left + node["x"], top + node["y"])
            self.wait(3500)
            if self.tracks() == sorted(expect):
                self.note(f"lineage panel: clicked the node of track {track}")
                return
        raise RuntimeError(f"Clicking track {track} loaded {self.tracks()}, not {expect}")

    def crop(
        self, slot: str, frame: str, box: list[float], *, width_mm: float | None, shows: str
    ) -> None:
        """Cut ``box`` (CSS px) from a full frame and record how legible it will be.

        ``width_mm`` is the width the crop is placed at; None takes the narrowest width,
        to half a millimetre, at which its smallest type is still 7 pt.
        """
        import math

        from PIL import Image

        path = self.frames / f"{frame}.png"
        if not path.exists():
            # park the pointer in the corner so no chart toolbar or tooltip is showing
            self.page.mouse.move(2, 2)
            self.wait(800)
            self.page.screenshot(path=str(path))
        box = [float(round(v)) for v in box]
        texts = self.page.evaluate(TEXT_JS, box)
        smallest = min(size for size, _ in texts)
        css_width = box[2] - box[0]
        if width_mm is None:
            width_mm = math.ceil(css_width * MIN_TEXT_MM / smallest * 2) / 2
        text_pt = smallest * width_mm / css_width * 72 / 25.4
        ppi = css_width * self.ratio / (width_mm / 25.4)
        if text_pt < 7 or ppi < 300:
            tiny = sorted({t for size, t in texts if size == smallest})[:4]
            raise RuntimeError(
                f"{slot}: {smallest:g} px type ({tiny}) would be {text_pt:.2f} pt at {ppi:.0f} ppi "
                f"in a {css_width:.0f} px crop placed {width_mm} mm wide"
            )
        with Image.open(path) as image:
            cut = image.crop(tuple(int(v * self.ratio) for v in box))
            cut.save(self.out / f"{slot}.png", optimize=True)
        self.panels[slot] = {
            "file": f"{slot}.png",
            "sha256": sha256(self.out / f"{slot}.png"),
            "shows": shows,
            "frame": f"{frame}.png",
            "frame_sha256": sha256(path),
            "window_css_px": list(self.page.viewport_size.values()),
            "box_css_px": [int(v) for v in box],
            "device_pixel_ratio": self.ratio,
            "size_px": list(cut.size),
            "css_width_px": int(css_width),
            "font_css_px": smallest,
            "smallest_text": sorted({t for size, t in texts if size == smallest})[:6],
            "width_mm": width_mm,
            "text_pt_placed": round(text_pt, 2),
            "ppi_placed": round(ppi),
            "redactions": [],
            "actions": list(self.actions),
        }


def scroll_rail(session: Session, control: str, y: float) -> None:
    """Scroll the rail so the bottom of ``control`` sits at window height ``y``."""
    session.page.evaluate(
        """([control, y]) => { const field = document.querySelector(control);
          let box = field.parentElement;
          while (box && box.scrollHeight <= box.clientHeight + 1) box = box.parentElement;
          box.scrollTop += field.getBoundingClientRect().bottom - y; }""",
        [control, y],
    )
    session.note("rail: scrolled so the Chart section is beside the main chart")
    session.wait(800)


def kpi_values(page) -> dict[str, str]:
    cards = page.evaluate(
        "() => [...document.querySelectorAll('#dv-kpis .mantine-Card-root, #dv-kpis > div > div')]"
        ".map(e => e.innerText.split('\\n').map(s => s.trim()).filter(Boolean))"
    )
    return {" ".join(card[:-1]): card[-1] for card in cards if len(card) >= 2}


def capture_overview(session: Session) -> dict:
    """Panel A: the rail's Chart section beside the chart of every track, and the KPI cards."""
    page = session.page
    page.locator("#dv-max-tracks").scroll_into_view_if_needed()
    page.locator("#dv-max-tracks").fill("374")
    page.keyboard.press("Tab")
    session.note("rail, Max tracks to plot: typed 374")
    session.wait(6000)
    session.frame_window(MAIN_WINDOW, 1290)
    chart = session.rect("#panel-chart")
    lineage = session.rect("#panel-lineage")
    right = (chart[2] + lineage[0]) / 2
    # from under the panel's drag bar to the panel's lower edge
    top = page.get_by_text("Main chart", exact=True).bounding_box()["y"] - 10
    bottom = chart[3] + 2
    # line the rail up so the crop holds the Chart section from its title to Facet by:
    # the Tracks field ends above the crop and the Marker size label starts below it
    tracks_end = session.rect("#dv-tracks")[3] + 12
    marker_label = session.rect("#dv-facet")[3] + 20
    spare = (marker_label - tracks_end) - (bottom - top)
    if spare < 2:
        raise RuntimeError(f"The crop is {-spare:.0f} px taller than the rail's Chart section")
    scroll_rail(session, "#dv-facet", bottom - 20 + spare / 2)
    session.wait(2500)
    session.crop(
        "A1",
        "A_overview",
        [0, top, right, bottom],
        width_mm=174.0,
        shows="the rail's Chart section beside the main chart, every track plotted",
    )
    kpis = session.rect("#dv-kpis")
    axes = page.evaluate(AXES_JS)
    session.crop(
        "A2",
        "A_overview",
        kpis,
        width_mm=174.0,
        shows="the KPI cards for the whole scene",
    )
    return {
        "kpi": kpi_values(page),
        "track_badge": page.locator("#dv-track-count").inner_text(),
        "chart_traces": len(axes["traces"]),
        "x_title": axes["x_title"],
        "y_title": axes["y_title"],
        "quality_control": {
            "outlier_factor": page.locator('#dv-outlier-factor [role="slider"]').get_attribute(
                "aria-valuenow"
            ),
            "outlier_direction": page.evaluate(
                "() => document.querySelector('#dv-outlier-direction input:checked').value"
            ),
            "qc_mode": page.evaluate(
                "() => document.querySelector('#dv-qc-mode input:checked').value"
            ),
            "note": "the viewer's defaults; no quality-control setting was touched",
        },
        "rail": {
            "type": page.locator("#dv-chart-type").input_value(),
            "x": page.locator("#dv-x").input_value(),
            "color_by": page.locator("#dv-color").input_value(),
            "max_tracks": page.locator("#dv-max-tracks").input_value(),
        },
    }


def capture_lineage(session: Session) -> dict:
    """Panel B: the lineage panel after the click, in a window narrow enough for its labels."""
    session.click_lineage(FAMILY_CELL, FAMILY)
    session.frame_window(RAIL_PX + 676, 1300)
    # the focused tree puts the mother's label under the plot's toolbar; zoom out one step
    session.page.locator('#dv-lineage .modebar-btn[data-attr="zoom"][data-val="out"]').click()
    session.note("lineage panel toolbar: pressed Zoom out once")
    session.wait(2000)
    panel = session.rect("#panel-lineage")
    title = session.rect("#dv-lineage-view")
    highlighted = session.page.evaluate(HIGHLIGHT_JS)
    session.crop(
        "B",
        "B_lineage",
        [panel[0], title[1] - 12, panel[2], panel[3] + 2],
        width_mm=None,
        shows="the lineage panel after clicking the node of track 147",
    )
    return {"tracks_field": session.tracks(), "lineage_nodes": highlighted}


def capture_family(session: Session) -> dict:
    """Panel C: the main chart once the lineage click has loaded the four tracks."""
    page = session.page
    session.resize(*SETUP_WINDOW)
    session.click_lineage(FAMILY_CELL, FAMILY)
    session.frame_window(MAIN_WINDOW, 1400)
    panel = session.rect("#panel-chart")
    title = session.rect("#dv-track-count")
    axes = page.evaluate(AXES_JS)
    session.crop(
        "C",
        "C_family",
        [panel[0], title[1] - 8, panel[2], panel[3] + 2],
        width_mm=None,
        shows="the main chart after the lineage click: mother, cell and daughters",
    )
    return {
        "tracks_field": session.tracks(),
        "kpi": kpi_values(page),
        "track_badge": page.locator("#dv-track-count").inner_text(),
        "chart_traces": axes["traces"],
        "x_title": axes["x_title"],
    }


def capture_fit(session: Session) -> dict:
    """Panel D: the main chart maximized, a box selection and the linear fit to it."""
    page = session.page
    session.resize(SETUP_WINDOW[0], 1120)
    session.pick("#dv-chart-type", "line+markers", "rail, Type")
    session.resize(MAIN_WINDOW - 22, 1120)
    page.locator("#panel-chart").locator('[id*="dv-maximize"]').click()
    session.note("main chart: pressed its maximize button")
    session.wait(4000)
    axes = page.evaluate(AXES_JS)
    page.locator("#dv-chart").hover()
    page.locator('#dv-chart .modebar-btn[data-val="select"]').click()
    session.note("main chart toolbar: chose Box Select")
    lo, hi = axes["x_range"]

    def x_px(hours: float) -> float:
        return axes["x0"] + (hours - lo) / (hi - lo) * axes["width"]

    start = (x_px(FIT_HOURS[0]), axes["y0"] + 3)
    end = (x_px(FIT_HOURS[1]), axes["y0"] + axes["height"] - 3)
    page.mouse.move(*start)
    page.mouse.down()
    page.mouse.move((start[0] + end[0]) / 2, (start[1] + end[1]) / 2, steps=6)
    page.mouse.move(*end, steps=6)
    page.mouse.up()
    session.note(f"main chart: dragged a box from {FIT_HOURS[0]} h to {FIT_HOURS[1]} h")
    session.wait(2500)
    selected = page.evaluate(SELECTED_JS)
    page.locator("#dv-fit-linear").click()
    session.note("Regression fit: pressed Fit linear")
    session.wait(4000)
    fitted = page.evaluate(AXES_JS)
    panel = session.rect("#panel-chart")
    title = session.rect("#dv-track-count")
    session.crop(
        "D",
        "D_fit",
        [panel[0], title[1] - 8, panel[2], panel[3] + 2],
        width_mm=174.0,
        shows="the maximized main chart with the box selection and the linear fit",
    )
    return {
        "tracks_field": session.tracks(),
        "chart_traces": fitted["traces"],
        "x_title": fitted["x_title"],
        "fit_annotation": fitted["annotations"],
        "fit_status": page.locator("#dv-fit-status").inner_text(),
        "selected_points": len(selected),
        "selected_tracks": sorted({int(p[0]) for p in selected}),
        "selected_timepoints": [min(int(p[1]) for p in selected), max(int(p[1]) for p in selected)],
    }


def capture_table(session: Session) -> dict:
    """Panel E: a table panel added from the palette, on the rows where track 11 divides."""
    page = session.page
    session.resize(SETUP_WINDOW[0], 1120)
    page.locator("#panel-chart").locator('[id*="dv-maximize"]').click()
    session.note("main chart: pressed its maximize button again to restore the grid")
    session.wait(3000)
    page.locator("#dv-add-menu-target").click()
    session.wait(800)
    page.get_by_role("menuitem", name="table", exact=True).click()
    session.note("Add panel: chose table")
    session.wait(4000)
    if session.tracks() != sorted(FAMILY):
        raise RuntimeError(f"Adding the table changed the selection to {session.tracks()}")
    session.resize(MAIN_WINDOW, 1120)
    item = page.locator("#dv-grid .react-grid-item", has=page.get_by_text("Filtered objects"))
    item.locator('[id*="dv-maximize"]').click()
    session.note("table panel: pressed its maximize button")
    session.wait(3000)
    handles = page.locator(".ag-header-cell-resize")
    for index in range(handles.count()):
        handles.nth(index).dblclick()
        session.wait(400)
    session.note("table: double-clicked each column edge to fit the column to its contents")
    for column, shift in TABLE_NARROWED.items():
        edge = page.locator(f'.ag-header-cell[col-id="{column}"] .ag-header-cell-resize')
        box = edge.bounding_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x - shift, y, steps=6)
        page.mouse.up()
        session.wait(500)
    session.note(f"table: dragged the edges of {', '.join(TABLE_NARROWED)} to narrow them")
    page.evaluate(
        "(y) => { document.querySelector('.ag-body-viewport').scrollTop = y; }",
        TABLE_FIRST_ROW * TABLE_ROW_PX,
    )
    session.note(f"table: scrolled down {TABLE_FIRST_ROW} rows")
    session.wait(1500)
    body = session.rect(".ag-body-viewport")
    rows = page.evaluate(
        """([top, bottom]) => [...document.querySelectorAll('.ag-center-cols-container .ag-row')]
          .map(row => [row.getBoundingClientRect().y, [...row.querySelectorAll('.ag-cell')]
            .map(cell => [cell.getAttribute('col-id'), cell.textContent.trim()])])
          .filter(([y]) => y >= top - 1 && y + 5 < bottom).sort((a, b) => a[0] - b[0])
          .map(([y, cells]) => Object.fromEntries(cells))""",
        [body[1], body[1] + TABLE_ROWS * TABLE_ROW_PX],
    )
    panel = session.rect(f"#{item.locator('[id^=panel-]').first.get_attribute('id')}")
    title = item.get_by_text("Rows per page").bounding_box()
    session.crop(
        "E",
        "E_table",
        [panel[0], title["y"] - 10, panel[2], body[1] + TABLE_ROWS * TABLE_ROW_PX + 1],
        width_mm=174.0,
        shows="the table panel for the same tracks, at the rows where track 11 divides",
    )
    return {
        "rows": rows,
        "rows_total": page.locator(".ag-paging-row-summary-panel").inner_text(),
        "kpi": kpi_values(page),
    }


def capture(args: argparse.Namespace) -> dict:
    from playwright.sync_api import sync_playwright

    out, project, bfs = args.out.resolve(), args.project.resolve(), args.bfs.resolve()
    frames = args.frames.resolve()
    project_receipt = verified_project_receipt(project)
    # New crops are staged with the scratch frames, outside the repository, and replace the
    # published capture only once every step has succeeded, so a failed rerun leaves the
    # existing capture loadable.
    staging = frames / "staged_capture"
    frames.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir()
    for stale in frames.glob("*.png"):
        stale.unlink()
    url = f"http://127.0.0.1:{args.port}/"
    viewer, command = start_viewer(bfs, project, args.port, frames / "viewer.log")
    on_screen: dict[str, dict] = {}
    panels: dict[str, dict] = {}
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            version = browser.version
            for ratio, steps in (
                (
                    3,
                    (
                        ("A", capture_overview),
                        ("C", capture_family),
                        ("D", capture_fit),
                        ("E", capture_table),
                    ),
                ),
                (4, (("B", capture_lineage),)),
            ):
                context = browser.new_context(device_scale_factor=ratio)
                session = Session(context.new_page(), ratio, frames, staging)
                session.open(url)
                for name, step in steps:
                    on_screen[name] = step(session)
                panels.update(session.panels)
                context.close()
            browser.close()
    finally:
        viewer.terminate()
    version_line = next(
        line
        for line in (bfs / "bfs2" / "__init__.py").read_text().splitlines()
        if line.startswith("__version__")
    )
    receipt = {
        "figure": "supp_figure_12",
        "date": args.date,
        "route": (
            "window capture: BFS2's Data Viewer (bfs2.ui.dashboard.launch) served on localhost "
            "and opened in headless Chromium driven by Playwright; no chart was exported or "
            "redrawn"
        ),
        "bfs2_sha": git(bfs, "rev-parse", "HEAD"),
        "bfs2_dirty": bool(git(bfs, "status", "--porcelain")),
        "bfs_version": version_line.split('"')[1],
        "bfs2_installed": False,
        "bfs2_not_imported": "torch, cupy, tensorrt, napari and pywebview are not installed",
        "browser": f"Chromium {version}, headless, driven by Playwright",
        "python": platform.python_version(),
        "packages": {name: metadata.version(name) for name in PACKAGES},
        "os": platform.platform(),
        "theme": "light (the header's toggle); the charts keep the viewer's dark plot style",
        "zoom": "100%; device pixel ratio 3, and 4 for panel B",
        "commands": [
            "uv run python scripts/build_data_viewer_project.py <project>",
            "python scripts/capture_data_viewer.py --bfs <BFS checkout> --project <project> "
            f"--out data/{out.name} --date {args.date}",
            "started by the capture script: PYTHONPATH=<BFS checkout> python "
            + " ".join(command[1:4])
            + f" <project> --session-id figure-s12 --port {args.port}",
        ],
        "dataset": project_receipt["source"],
        "project": {k: project_receipt[k] for k in project_receipt if k != "source"},
        "napari": (
            "not launched: the image volumes are not on this machine, so the paired napari "
            "window that selections filter is not shown"
        ),
        "family": {
            "clicked_track": FAMILY_CELL,
            "lineage_view": "Parent → daughters",
            "tracks": FAMILY,
            "fit_box_hours": list(FIT_HOURS),
        },
        "on_screen": on_screen,
        "panels": dict(sorted(panels.items())),
        "capture": {
            "crops": (
                "Rectangles cut from full frames at the device pixel ratio; no resampling, "
                "retouching or redaction. The header, which shows local folder paths, is "
                "outside every crop."
            ),
            "frames": (
                "Full frames are scratch and are not kept. This script regenerates them. "
                "Reruns on this machine repeated the crops byte for byte, except that the "
                "lineage crop differed between some runs in the row of its view toggle "
                "(about 1,300 of 1.8 million pixels)."
            ),
        },
    }
    (staging / "receipt.json").write_text(json.dumps(receipt, indent=1, ensure_ascii=False) + "\n")
    publish_capture(staging, out)
    return receipt


def verified_project_receipt(project: Path) -> dict:
    """The project's receipt, once every file it lists is checked against its recorded hash.

    The capture copies these hashes into its own receipt, so they must describe the project
    the viewer is about to load, not the one that was built.
    """
    receipt = json.loads((project / "project_receipt.json").read_text())
    for name, entry in receipt["files"].items():
        path = project / name
        if not path.is_file():
            raise RuntimeError(
                f"{path}: listed in project_receipt.json but missing; rebuild the project"
            )
        if sha256(path) != entry["sha256"]:
            raise RuntimeError(
                f"{path}: changed since project_receipt.json was written; rebuild the project"
            )
    return receipt


def publish_capture(staging: Path, out: Path) -> None:
    """Replace the capture folder ``out`` with the finished one in ``staging``.

    The staging folder sits with the scratch frames, possibly on another drive, so the
    new capture is first copied into a sibling of ``out``: a copy that fails there, even
    part-way through a file, never touches ``out``. The two folders are then swapped
    with renames, which on one drive either happen or do not, and the swap is undone if
    the second rename fails. ``out`` therefore holds the old capture or the new one,
    never a mix.
    """
    incoming = out.with_name(f".{out.name}.incoming")
    previous = out.with_name(f".{out.name}.previous")
    if previous.exists() and not out.exists():
        os.replace(previous, out)  # an earlier run stopped between the two renames
    for leftover in (incoming, previous):
        shutil.rmtree(leftover, ignore_errors=True)
    try:
        shutil.copytree(staging, incoming)
    except BaseException:
        shutil.rmtree(incoming, ignore_errors=True)
        raise
    if out.exists():
        os.replace(out, previous)
    try:
        os.replace(incoming, out)
    except BaseException:
        if previous.exists():
            os.replace(previous, out)
        shutil.rmtree(incoming, ignore_errors=True)
        raise
    shutil.rmtree(previous, ignore_errors=True)
    shutil.rmtree(staging)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bfs", type=Path, required=True, help="BFS2 checkout (read only)")
    parser.add_argument("--project", type=Path, required=True, help="built viewer project")
    parser.add_argument("--out", type=Path, required=True, help="data/data_viewer_screenshots_*")
    parser.add_argument("--frames", type=Path, default=Path("/tmp/data_viewer_frames"))
    parser.add_argument("--date", required=True, help="capture date, YYYY-MM-DD")
    parser.add_argument("--port", type=int, default=8062)
    receipt = capture(parser.parse_args())
    for slot, panel in receipt["panels"].items():
        print(slot, panel["size_px"], f"{panel['text_pt_placed']} pt", f"{panel['ppi_placed']} ppi")


if __name__ == "__main__":
    main()
