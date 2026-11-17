import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_ctc_validation import (
    MISSING,
    common_settings_change,
    settings_change_record,
    settings_difference,
)


def test_settings_change_record_keeps_types_and_omits_an_absent_side():
    change = settings_difference({"n": "1", "flag": False, "added": 2}, {"n": 1, "flag": True})
    assert settings_change_record(change) == {
        "added": {"current": 2},
        "flag": {"previous": True, "current": False},
        "n": {"previous": 1, "current": "1"},
    }


def test_settings_difference_lists_added_removed_and_changed_settings():
    previous = {"a": 1, "b": True, "gone": "x"}
    current = {"a": 1, "b": False, "new": 2}
    assert settings_difference(current, previous) == {
        "b": (True, False),
        "gone": ("x", MISSING),
        "new": (MISSING, 2),
    }


def test_settings_difference_is_empty_for_equal_settings():
    assert settings_difference({"a": 1}, {"a": 1}) == {}


def test_common_settings_change_accepts_one_change_shared_by_every_sequence():
    change = {"new": (MISSING, 1)}
    assert common_settings_change([dict(change), dict(change), dict(change)]) == change
    assert common_settings_change([{}, {}]) == {}


@pytest.mark.parametrize(
    "differences",
    [
        [{"new": (MISSING, 1)}, {"new": (MISSING, 2)}],
        [{"new": (MISSING, 1)}, {}],
        [{}, {"track_radius": (5, 6)}],
    ],
)
def test_common_settings_change_refuses_a_change_that_varies_between_sequences(differences):
    with pytest.raises(ValueError, match="differs between sequences"):
        common_settings_change(differences)
