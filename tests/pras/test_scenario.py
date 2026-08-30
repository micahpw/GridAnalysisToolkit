"""Public ``PrasScenario`` API."""

import pytest

from gat.pras.system import SystemModel
from gat.scenariohandlers import PrasScenario
from tests.pras.conftest import island, two_region_transfer


def test_lazy_export():
    import gat

    assert gat.PrasScenario is PrasScenario


def test_assess_unpacks_requested_results():
    sys = island(load=100.0, capacity=50.0, n_timesteps=4)
    scenario = PrasScenario(system=sys)
    shortfall = scenario.assess(samples=2, seed=1, results=("shortfall",))
    assert shortfall.eue() == pytest.approx(200.0)
    assert scenario.lole() == pytest.approx(4.0)
    assert scenario.eue() == pytest.approx(200.0)


def test_assess_returns_tuple_for_multiple_results():
    sys = two_region_transfer()
    scenario = PrasScenario(system=sys)
    shortfall, flow = scenario.assess(samples=2, seed=1, results=("shortfall", "flow"))
    assert shortfall.eue() == pytest.approx(0.0)
    assert flow is not None
    assert flow.shape[0] == 2


def test_shortfall_group_by_region():
    sys = island(load=100.0, capacity=50.0, n_timesteps=4)
    scenario = PrasScenario(system=sys)
    scenario.assess(samples=2, seed=1)
    frame = scenario.shortfall(group_by="region")
    assert list(frame.index) == ["Island"]
    assert frame.loc["Island", "eue_mwh"] == pytest.approx(200.0)
    aliased = scenario.query("shortfall", group_by=["gen_area"])
    assert aliased.loc["Island", "lole_hours"] == pytest.approx(4.0)


def test_query_hourly_system_totals():
    sys = island(load=100.0, capacity=50.0, n_timesteps=3)
    scenario = PrasScenario(system=sys)
    scenario.assess(samples=1, seed=0)
    hourly = scenario.shortfall()
    assert len(hourly) == 3
    assert hourly["shortfall_mw"].iloc[0] == pytest.approx(50.0)


def test_assess_required_before_metrics():
    scenario = PrasScenario(system=island())
    with pytest.raises(RuntimeError, match="assess"):
        scenario.lole()


def test_from_pras_file(tmp_path):
    sys = island(load=40.0, capacity=100.0, n_timesteps=6)
    path = tmp_path / "sys.pras"
    sys.to_pras(path)
    scenario = PrasScenario(path)
    scenario.assess(samples=2, seed=1)
    assert scenario.eue() == pytest.approx(0.0)
    assert "Island" in repr(scenario) or "sys" in repr(scenario)


def test_plot_requires_assessment(tmp_path):
    pytest.importorskip("matplotlib")
    sys = island(load=100.0, capacity=50.0, n_timesteps=4)
    scenario = PrasScenario(system=sys)
    scenario.assess(samples=1, seed=1)
    ax = scenario.plot.eue(group_by="region")
    assert ax is not None
