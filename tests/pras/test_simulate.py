"""Sequential Monte Carlo behaviour on tiny systems."""

import numpy as np
import pytest

from gat.pras.simulate import sequential_monte_carlo
from gat.pras.system import fail_repair
from tests.pras.conftest import island, island_with_storage, two_region_transfer


def test_island_surplus_has_zero_eue():
    sys = island(load=50.0, capacity=100.0, n_timesteps=24)
    result = sequential_monte_carlo(sys, samples=4, seed=1)
    assert result.eue() == pytest.approx(0.0)
    assert result.lole() == pytest.approx(0.0)
    assert result.lolp() == pytest.approx(0.0)


def test_island_deficit_is_deterministic():
    hours = 10
    sys = island(load=100.0, capacity=50.0, n_timesteps=hours)
    result = sequential_monte_carlo(sys, samples=3, seed=7)
    # 50 MW shortfall × 10 h = 500 MWh, every sample.
    assert result.eue() == pytest.approx(500.0)
    assert result.lole() == pytest.approx(float(hours))
    assert result.lolp() == pytest.approx(1.0)
    assert result.lole("Island") == pytest.approx(float(hours))
    assert result.eue("Island") == pytest.approx(500.0)


def test_forced_outages_create_shortfall():
    # λ=1, μ=0: the unit fails on the first draw of every sample and never
    # returns, so the island is short 50 MW for the entire horizon.
    hours = 8
    sys = island(load=50.0, capacity=100.0, n_timesteps=hours, failure=1.0, repair=0.0)
    result = sequential_monte_carlo(sys, samples=5, seed=1)
    assert result.eue() == pytest.approx(50.0 * hours)
    assert result.lole() == pytest.approx(float(hours))


def test_seeded_reproducibility():
    sys = island(load=80.0, capacity=100.0, n_timesteps=48, failure=0.2, repair=0.3)
    a = sequential_monte_carlo(sys, samples=8, seed=42)
    b = sequential_monte_carlo(sys, samples=8, seed=42)
    c = sequential_monte_carlo(sys, samples=8, seed=43)
    np.testing.assert_array_equal(a.shortfall, b.shortfall)
    assert not np.array_equal(a.shortfall, c.shortfall)


def test_inter_region_transfer_clears_deficit():
    isolated = two_region_transfer(transfer_mw=0.0)
    connected = two_region_transfer(transfer_mw=100.0)
    iso = sequential_monte_carlo(
        isolated, samples=2, seed=1, results=("shortfall", "flow")
    )
    con = sequential_monte_carlo(
        connected, samples=2, seed=1, results=("shortfall", "flow")
    )
    # B is 40 MW short without the interface (50 load − 10 local gen).
    assert iso.eue("B") == pytest.approx(40.0 * isolated.n_timesteps)
    assert iso.eue("A") == pytest.approx(0.0)
    assert con.eue() == pytest.approx(0.0)
    assert con.lole() == pytest.approx(0.0)
    # Flow A→B should sit at 40 MW.
    assert con.flow is not None
    assert con.flow.mean() == pytest.approx(40.0)


def test_storage_covers_shortfall_when_full():
    covered = island_with_storage(initial_soc=1.0, energy=200.0, power=100.0)
    empty = island_with_storage(initial_soc=0.0, energy=200.0, power=100.0)
    full = sequential_monte_carlo(
        covered, samples=2, seed=1, results=("shortfall", "storage_energy")
    )
    dry = sequential_monte_carlo(empty, samples=2, seed=1)
    # 50 MW deficit × 2 h = 100 MWh; a 200 MWh battery starting full covers it.
    assert full.eue() == pytest.approx(0.0)
    assert dry.eue() == pytest.approx(100.0)
    assert full.storage_energy is not None
    # SOC should have dropped by 50 MWh per hour.
    assert full.storage_energy[0, -1, 0] == pytest.approx(100.0)


def test_fail_repair_helper_is_monotonic():
    low = fail_repair(0.01, mttr_hours=10.0, dt_hours=1.0)
    high = fail_repair(0.2, mttr_hours=10.0, dt_hours=1.0)
    assert 0 < low[0] < high[0] < 1
    assert low[1] == pytest.approx(high[1])  # same MTTR → same μ
