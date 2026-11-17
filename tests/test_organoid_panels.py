"""Figure 6 is drawn to the journal page from the frozen tables, in CRM-legal colours."""

import itertools

import numpy as np
import pytest

from bfs_figures.library.visualize import organoid_panels as op
from bfs_figures.settings import figures as spec
from bfs_figures.settings.colors import assert_crm_safe
from bfs_figures.workflows.figures import figure_6


def test_page_is_a_journal_page_and_panels_stay_on_it():
    page_limit_mm = spec.MAX_PAGE_IN[1] * spec.MM_PER_INCH
    assert page_limit_mm >= figure_6.PAGE_HEIGHT_MM
    assert set(figure_6.PANEL_BOX_MM) == set(figure_6.PANELS)
    assert all(letter.isupper() for letter in figure_6.PANELS)
    for x, y, width, height in figure_6.PANEL_BOX_MM.values():
        assert x >= 0 and x + width <= spec.COLUMN_FULL_MM
        assert y >= 0 and y + height <= figure_6.PAGE_HEIGHT_MM
    boxes = sorted(figure_6.PANEL_BOX_MM.values(), key=lambda b: (b[1], b[0]))
    for (x0, y0, w0, h0), (x1, y1, _w1, _h1) in itertools.pairwise(boxes):
        assert y1 >= y0 + h0 or x1 >= x0 + w0, "panels overlap"


def test_palettes_avoid_the_red_green_pair():
    for name, palette in op.PALETTES.items():
        assert_crm_safe(palette, name)
    # everything a reader sees together in panel E: founders, marks and both greys
    assert_crm_safe([*op.FOUNDER_COLORS.values(), op.FALSE_CALL, op.UNASSIGNED], "lineage panel")


def test_time_axis_compresses_only_the_shared_context():
    assert op.time_x(1) == 0
    assert op.time_x(op.FIRST_TRACKED) == pytest.approx(op.EARLY_FRACTION)
    assert op.time_x(op.LAST_FRAME) == pytest.approx(1)
    later = [op.time_x(t) for t in (100, 200, 300)]
    assert np.diff(later) == pytest.approx([later[1] - later[0]] * 2)


def test_family_bands_follow_the_largest_tree_in_any_arm():
    bands, total = op.family_bands()
    assert set(bands) == set(op.founder_order()) == {1, 2, 3, 4}
    starts = [bands[f][0] for f in op.founder_order()]
    assert starts == sorted(starts)
    last = op.founder_order()[-1]
    assert total == bands[last][0] + bands[last][1] + 5


def test_example_pixels_are_repeated_whole_not_resampled():
    image = np.arange(32 * 246, dtype=float).reshape(32, 246)
    out = op._print_pixels(image, side_mm=18.0)
    assert out.shape[1] == 246  # XY sampling already exceeds 300 ppi at this size
    factor = out.shape[0] // 32
    assert out.shape[0] == 32 * factor >= spec.DPI_COLOR * 18.0 / spec.MM_PER_INCH
    assert np.array_equal(out[::factor], image)
    assert set(np.unique(out)) == set(np.unique(image))


def test_heatmap_scores_are_the_released_tables():
    ctc = op.table("gold_ctc.csv").set_index("arm")
    founders = op.table("gold_founders.csv")
    assert round(ctc.loc["bfs_dn", "TRA"], 3) == 0.991
    assert round(ctc.loc["bfs_dn", "BC2"], 2) == 0.79
    best = founders[(founders.arm == "bfs_dn") & (founders.t == 262)].iloc[0]
    assert (best.n_correct, best.n_gold) == (25, 30)
