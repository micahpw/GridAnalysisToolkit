"""Public ``PrasScenario`` API — reads PRAS JSON exports, does not simulate."""

import json

import pytest

from gat.pras import load_shortfall
from gat.scenariohandlers import PrasScenario


def _write_export(path, *, lole=12.5, eue=340.0, neue=1.2):
    payload = {
        "num_samples": 100,
        "type_params": {"N": 4, "L": 1, "T": "h", "P": "MW", "E": "MWh"},
        "sys_attributes": {},
        "timestamps": [
            "2015-01-01T00:00:00+00:00",
            "2015-01-01T01:00:00+00:00",
            "2015-01-01T02:00:00+00:00",
            "2015-01-01T03:00:00+00:00",
        ],
        "eue": {"mean": eue, "stderror": 4.0},
        "lole": {"mean": lole, "stderror": 0.5},
        "neue": {"mean": neue, "stderror": 0.01},
        "region_results": [
            {
                "name": "A",
                "eue": {"mean": 200.0, "stderror": 2.0},
                "lole": {"mean": 8.0, "stderror": 0.3},
                "neue": {"mean": 0.7, "stderror": 0.0},
                "load": [80, 90, 100, 95],
                "peak_load": 100.0,
                "capacity": {"thermal": [120, 120, 120, 120]},
                "shortfall_mean": [0.0, 10.0, 40.0, 0.0],
                "shortfall_timestamps": [
                    "2015-01-01T01:00:00+00:00",
                    "2015-01-01T02:00:00+00:00",
                ],
            },
            {
                "name": "B",
                "eue": {"mean": 140.0, "stderror": 2.0},
                "lole": {"mean": 4.5, "stderror": 0.2},
                "neue": {"mean": 0.5, "stderror": 0.0},
                "load": [50, 55, 60, 52],
                "peak_load": 60.0,
                "capacity": {"wind": [40, 30, 20, 35]},
                "shortfall_mean": [0.0, 0.0, 20.0, 5.0],
                "shortfall_timestamps": ["2015-01-01T02:00:00+00:00"],
            },
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_lazy_export():
    import gat

    assert gat.PrasScenario is PrasScenario


def test_reads_json_metrics(tmp_path):
    path = _write_export(tmp_path / "pras_results.json")
    scenario = PrasScenario(path)
    assert scenario.lole() == pytest.approx(12.5)
    assert scenario.eue() == pytest.approx(340.0)
    assert scenario.neue() == pytest.approx(1.2)
    assert scenario.lole("A") == pytest.approx(8.0)
    assert scenario.eue("B") == pytest.approx(140.0)


def test_reads_directory(tmp_path):
    _write_export(tmp_path / "pras_results.json", lole=3.0, eue=9.0)
    scenario = PrasScenario(tmp_path)
    assert scenario.lole() == pytest.approx(3.0)
    assert scenario.eue() == pytest.approx(9.0)


def test_shortfall_group_by_region(tmp_path):
    scenario = PrasScenario(_write_export(tmp_path / "pras_results.json"))
    frame = scenario.shortfall(group_by="region")
    assert list(frame.index) == ["A", "B"]
    assert frame.loc["A", "eue"] == pytest.approx(200.0)
    aliased = scenario.query("shortfall", group_by=["gen_area"])
    assert aliased.loc["B", "lole"] == pytest.approx(4.5)


def test_hourly_system_shortfall(tmp_path):
    scenario = PrasScenario(_write_export(tmp_path / "pras_results.json"))
    hourly = scenario.shortfall()
    assert len(hourly) == 4
    # A + B at hour 2: 40 + 20
    assert hourly["shortfall_mean"].iloc[2] == pytest.approx(60.0)


def test_rejects_non_results_json(tmp_path):
    path = tmp_path / "not.json"
    path.write_text(json.dumps({"hello": "world"}), encoding="utf-8")
    with pytest.raises(ValueError, match="not a PRAS shortfall export"):
        load_shortfall(path)


def test_plot_from_export(tmp_path):
    pytest.importorskip("matplotlib")
    scenario = PrasScenario(_write_export(tmp_path / "pras_results.json"))
    ax = scenario.plot.eue()
    assert ax is not None
