import json

from promptgauge.report import comparison_table, to_dict
from promptgauge.runner import AxisComparison
from promptgauge.stats import paired_compare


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
