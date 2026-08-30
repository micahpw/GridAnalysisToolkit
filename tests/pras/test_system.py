"""HDF5 round-trip and ``.pras`` layout tests."""

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from gat.pras.system import Generator, Region, SystemModel
from tests.pras.conftest import island, island_with_storage, two_region_transfer


def test_roundtrip_island(tmp_path):
    sys = island(load=90.0, capacity=150.0, n_timesteps=12)
    path = tmp_path / "island.pras"
    sys.to_pras(path)
    loaded = SystemModel.from_pras(path)
    assert loaded.region_names == ["Island"]
    assert loaded.n_timesteps == 12
    assert loaded.n_generators == 1
    np.testing.assert_allclose(loaded.load, sys.load)
    np.testing.assert_allclose(loaded.gen_capacity, sys.gen_capacity)
    np.testing.assert_allclose(loaded.gen_failure, sys.gen_failure)
    assert loaded.timestep_unit == "h"
    assert loaded.power_unit == "MW"


def test_roundtrip_preserves_timestep_major_on_disk(tmp_path):
    sys = island(n_timesteps=10)
    path = tmp_path / "shape.pras"
    sys.to_pras(path)
    with h5py.File(path, "r") as f:
        cap = f["generators/capacity"]
        load = f["regions/load"]
        # C-order / h5py: (timesteps, entities)
        assert cap.shape == (10, 1)
        assert load.shape == (10, 1)
        assert f.attrs["pras_dataversion"] in {b"v0.7.0", "v0.7.0"}
        core = f["generators/_core"][()]
        assert core.dtype.names == ("name", "category", "region")


def test_roundtrip_two_region_writes_lines_and_interfaces(tmp_path):
    sys = two_region_transfer(transfer_mw=75.0)
    path = tmp_path / "xfer.pras"
    sys.to_pras(path)
    loaded = SystemModel.from_pras(path)
    assert loaded.n_interfaces == 1
    assert loaded.n_lines == 1
    assert loaded.region_names == ["A", "B"]
    np.testing.assert_allclose(loaded.interface_forward, 75.0)
    with h5py.File(path, "r") as f:
        assert "interfaces" in f and "lines" in f
        assert f["interfaces/forwardcapacity"].shape[0] == sys.n_timesteps


def test_roundtrip_storage(tmp_path):
    sys = island_with_storage(initial_soc=0.5)
    path = tmp_path / "stor.pras"
    sys.to_pras(path)
    loaded = SystemModel.from_pras(path)
    assert loaded.n_storages == 1
    np.testing.assert_allclose(loaded.stor_energy_capacity, sys.stor_energy_capacity)
    np.testing.assert_allclose(loaded.stor_charge_efficiency, 1.0)


def test_from_pras_rejects_non_pras(tmp_path):
    path = tmp_path / "not.pras"
    with h5py.File(path, "w") as f:
        f.attrs["hello"] = "world"
    with pytest.raises(ValueError, match="not a PRAS"):
        SystemModel.from_pras(path)


def test_build_broadcasts_scalar_capacity():
    sys = SystemModel.build(
        regions=[Region("R", [10.0, 20.0, 30.0])],
        generators=[Generator("G", "R", capacity=40.0)],
    )
    assert sys.n_timesteps == 3
    assert sys.gen_capacity.shape == (1, 3)
    np.testing.assert_allclose(sys.gen_capacity, 40.0)
    np.testing.assert_allclose(sys.load[0], [10.0, 20.0, 30.0])
