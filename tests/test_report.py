import json

from promptgauge import stats
from promptgauge.report import (binary_note, comparison_table, meters_table, planning_notes, run_summary, to_dict)
from promptgauge.runner import AxisComparison
from promptgauge.stats import paired_binary, paired_compare


def test_constant_difference_is_reported_without_overstating_significance():
    result = paired_compare(
        {f"c{i}": [float(i)] for i in range(20)},
        {f"c{i}": [float(i + 5)] for i in range(20)},
    )
    comparison = AxisComparison("latency_ms", "observed", result, "can't tell")

    assert result.diff == 5
    assert result.p_value is None and result.t_lo is None and result.t_hi is None
    assert result.no_spread
    assert "(no spread)" in comparison_table([comparison], "A", "B", 1)
    payload = to_dict([comparison], 1, 2)
    assert payload["axes"][0]["no_spread"] is True
    assert json.loads(json.dumps(payload))["axes"][0]["diff"] == 5


def test_comparison_reports_paired_effect_and_holm_adjustment():
    a = {f"c{i}": [0.0] for i in range(6)}
    first = stats.paired_compare(a, {f"c{i}": [v] for i, v in enumerate([1, 1, 1, 1, 1, 2])})
    second = stats.paired_compare(a, {f"c{i}": [v] for i, v in enumerate([0.2, 0.8, 0.4, 1.1, 0.5, 0.9])})
    comps = [
        AxisComparison("latency_ms", "observed", first, "B higher"),
        AxisComparison("length_words", "observed", second, "B higher"),
    ]

    axes = to_dict(comps, 1, 2)["axes"]
    for item in axes:
        assert item["effect_size"] is not None
        assert item["effect_size_ci"][0] is not None
        assert item["effect_size_ci"][1] is not None
        assert item["p_value_holm"] >= item["p_value"]
    assert any(item["p_value_holm"] > item["p_value"] for item in axes)
    table = comparison_table(comps, "A", "B", 1)
    assert "paired dz (95% CI)" in table and "p (Holm)" in table
    assert "95% CI" in table and "95% CI (t)" not in table


def test_report_empty_and_nonestimable_sections():
    assert comparison_table([], "A", "B", 1) == "(nothing to compare)"
    assert planning_notes([], {}, {}) == ""
    assert binary_note(None) == ""


def test_report_planning_summary_meters_and_binary_note():
    a = {"correctness": {"c1": [1.0], "c2": [0.0]}}
    b = {"correctness": {"c1": [1.0], "c2": [1.0]}}
    comparison = AxisComparison("correctness", "observed", paired_compare(a["correctness"], b["correctness"]),
                                "can't tell")
    notes = planning_notes([comparison], a, b)
    assert "smallest difference" in notes and "Wilson 95%" in notes
    assert "correctness" in run_summary(a)
    assert "not stated" in meters_table([("A", {})])
    assert "Only the 1 flipped cases" in binary_note(paired_binary(a["correctness"], b["correctness"]))
