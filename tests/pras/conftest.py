"""Builders for small PRAS systems used by the unit tests."""

from gat.pras.system import (
    Generator,
    Interface,
    Line,
    Region,
    Storage,
    SystemModel,
)


def island(load=50.0, capacity=100.0, n_timesteps=24, failure=0.0, repair=1.0):
    """Single-region island. Surplus when capacity > load."""
    return SystemModel.build(
        regions=[Region("Island", load)],
        generators=[
            Generator(
                "G1",
                "Island",
                capacity=capacity,
                category="thermal",
                failure=failure,
                repair=repair,
            )
        ],
        n_timesteps=n_timesteps,
        name="island",
    )


def two_region_transfer(transfer_mw=100.0, line_failure=0.0):
    """Region A surplus, region B deficit; interface may move the surplus."""
    n = 8
    return SystemModel.build(
        regions=[Region("A", 40.0), Region("B", 50.0)],
        generators=[
            Generator("GA", "A", capacity=100.0, failure=0.0, repair=1.0),
            Generator("GB", "B", capacity=10.0, failure=0.0, repair=1.0),
        ],
        interfaces=[
            Interface(
                "A", "B", forward_capacity=transfer_mw, backward_capacity=transfer_mw
            )
        ],
        lines=[
            Line(
                "A-B",
                "A",
                "B",
                forward_capacity=transfer_mw,
                backward_capacity=transfer_mw,
                failure=line_failure,
                repair=1.0,
            )
        ],
        n_timesteps=n,
        name="two-region",
    )


def island_with_storage(initial_soc=1.0, energy=200.0, power=100.0):
    """Deficit island that storage can cover if it starts full."""
    return SystemModel.build(
        regions=[Region("Island", 100.0)],
        generators=[Generator("G1", "Island", capacity=50.0, failure=0.0, repair=1.0)],
        storages=[
            Storage(
                "BESS",
                "Island",
                charge_capacity=power,
                discharge_capacity=power,
                energy_capacity=energy,
                charge_efficiency=1.0,
                discharge_efficiency=1.0,
                carryover_efficiency=1.0,
                failure=0.0,
                repair=1.0,
                initial_soc=initial_soc,
            )
        ],
        n_timesteps=2,
        name="island-storage",
    )
