"""Unit tests for deterministic v3.2.2 two-parent hotspot label transfer."""

from __future__ import annotations

import pytest

from solar.v4 import v322_build


def _quad(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def test_transfer_ir_colour_hotspots_matches_1to1_and_keeps_other_domains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        v322_build,
        "classify_test_keys",
        lambda sub, dense_eo_min=40: {
            "ir_colour": ["test_set/IR/col_1.jpg"],
            "ir_grey_close": ["test_set/IR/grey_1.jpg"],
            "ir_grey_far": [],
            "eo_close": ["test_set/EO/eo_1.jpg"],
            "eo_dense": [],
        },
    )
    reason_col = "模組內部隱裂或電性異常導致局部發熱，建議現場檢測。"
    reason_grey = "旁路二極體異常導致局部條帶發熱，建議檢修。"
    reason_cr = "模組面板局部破裂，損傷位於表面。"

    geo_sub = {
        "test_set/IR/col_1.jpg": [
            # Originally hotspot in geo_sub, should revert to normal
            {
                "label": "hotspot",
                "points": _quad(0, 0, 10, 10),
                "reason": reason_col,
            },
            # Slightly shifted box matching source hotspot (IoU > 0.8)
            {"label": "solar_panel", "points": _quad(20.2, 0, 30.2, 10)},
        ],
        "test_set/IR/grey_1.jpg": [
            {"label": "solar_panel", "points": _quad(0, 0, 10, 10)},
            {
                "label": "hotspot",
                "points": _quad(20, 0, 30, 10),
                "reason": reason_grey,
            },
        ],
        "test_set/EO/eo_1.jpg": [
            {"label": "solar_panel", "points": _quad(0, 0, 50, 50)},
            {
                "label": "crack",
                "points": _quad(60, 0, 110, 50),
                "reason": reason_cr,
            },
        ],
    }
    src_sub = {
        "test_set/IR/col_1.jpg": [
            {"label": "solar_panel", "points": _quad(0, 0, 10, 10)},
            {
                "label": "hotspot",
                "points": _quad(20, 0, 30, 10),
                "reason": reason_col,
            },
        ],
        "test_set/IR/grey_1.jpg": [],
        "test_set/EO/eo_1.jpg": [],
    }

    merged, stats = v322_build.transfer_ir_colour_hotspots(geo_sub, src_sub)
    assert stats["matched_colour_hotspots"] == 1
    assert stats["unmatched_source_colour_hotspots"] == 0
    assert stats["solar_panel"] == 3
    assert stats["hotspot"] == 2
    assert stats["crack"] == 1

    col_objs = merged["test_set/IR/col_1.jpg"]
    assert [o["label"] for o in col_objs] == ["solar_panel", "hotspot"]
    assert "reason" not in col_objs[0]
    assert col_objs[1]["points"] == _quad(20.2, 0, 30.2, 10)
    assert col_objs[1]["reason"] == reason_col

    assert merged["test_set/IR/grey_1.jpg"] == geo_sub["test_set/IR/grey_1.jpg"]
    assert merged["test_set/EO/eo_1.jpg"] == geo_sub["test_set/EO/eo_1.jpg"]


def test_transfer_ir_colour_hotspots_raises_on_unmatched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        v322_build,
        "classify_test_keys",
        lambda sub, dense_eo_min=40: {"ir_colour": ["test_set/IR/col_1.jpg"]},
    )
    geo_sub = {
        "test_set/IR/col_1.jpg": [
            {"label": "solar_panel", "points": _quad(0, 0, 10, 10)}
        ]
    }
    src_sub = {
        "test_set/IR/col_1.jpg": [
            {
                "label": "hotspot",
                "points": _quad(100, 100, 110, 110),
                "reason": "模組內部隱裂或電性異常導致局部發熱，建議現場檢測。",
            }
        ]
    }
    with pytest.raises(ValueError, match="Unmatched source colour hotspots"):
        v322_build.transfer_ir_colour_hotspots(geo_sub, src_sub)
