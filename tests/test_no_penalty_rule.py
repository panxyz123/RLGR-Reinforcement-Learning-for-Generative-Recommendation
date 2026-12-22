"""The decision rule of analysis/analyze_no_penalty.py, as fixed before the runs."""
import helpers  # noqa: F401  (puts the repo root on the path)
import pytest

from analysis.analyze_no_penalty import verdict


@pytest.mark.parametrize("d, half_width, kl_ratio, expected", [
    (1.5, 0.6, 1.0, "main cause at this step"),
    (0.7, 0.6, 1.0, "part of the cause"),
    (0.1, 0.6, 1.0, "not the main cause"),
    (0.5, 0.6, 1.0, "undecided"),
    (1.5, 0.6, 0.3, "check failed"),
])
def test_rule(d, half_width, kl_ratio, expected):
    assert expected in verdict(d, half_width, kl_ratio)
