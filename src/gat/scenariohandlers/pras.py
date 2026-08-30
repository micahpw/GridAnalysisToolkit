"""PRAS resource-adequacy scenario handler.

``PrasScenario`` is a first-class GAT engine for Probabilistic Resource
Adequacy Suite (PRAS) ``.pras`` files. It does **not** inherit
:class:`~gat.scenariohandlers.base.BaseScenario`: resource-adequacy
metrics (LOLE / EUE / shortfall) are a different domain from PCM
dispatch, and this class is new — not a legacy handler.

The Sequential Monte Carlo engine is pure Python (see :mod:`gat.pras`)
so CI does not need Julia. Interactive visualization lives in Meridian,
not in this package.

Example
-------

.. code-block:: python

    from gat.scenariohandlers import PrasScenario

    scenario = PrasScenario("example_data/pras/rts_gmlc.pras")
    shortfall, flow = scenario.assess(
        samples=100,
        seed=1,
        results=("shortfall", "flow", "storage_energy"),
    )
    print(scenario.lole())   # hours / year
    print(scenario.eue())    # MWh / year
    print(scenario.shortfall(group_by="region"))
    print(scenario.query("shortfall", group_by=["region"]))
"""

from __future__ import annotations

import os
from typing import Optional, Sequence, Union

from gat.pras.results import AssessResult, GroupBy
from gat.pras.simulate import sequential_monte_carlo
from gat.pras.system import SystemModel


class PrasScenario:
    """Load a PRAS ``.pras`` system and run sequential Monte Carlo.

    Parameters
    ----------
    path:
        Path to a ``.pras`` HDF5 file. Ignored when ``system`` is given.
    system:
        An in-memory :class:`~gat.pras.system.SystemModel`. Useful for
        tests and for systems that were not written to disk.
    """

    _expected_model_type = "pras"

    def __init__(
        self,
        path: Optional[Union[str, os.PathLike]] = None,
        system: Optional[SystemModel] = None,
    ) -> None:
        if system is not None:
            self.system = system
            self.path = path
        elif path is not None:
            self.path = os.path.expanduser(str(path))
            self.system = SystemModel.from_pras(self.path)
        else:
            raise TypeError("PrasScenario requires a path or a SystemModel")
        self._result: Optional[AssessResult] = None
        self._plotter = None

    # ------------------------------------------------------------------
    # simulation
    # ------------------------------------------------------------------

    def assess(
        self,
        samples: int = 1000,
        seed: int = 1,
        results: Sequence[str] = ("shortfall",),
    ):
        """Run sequential Monte Carlo and retain traces for metric queries.

        Returns a tuple of the requested ``results`` names, matching the
        PRAS.jl ``assess(sys, SequentialMonteCarlo(...), Shortfall(), ...)``
        unpacking style. Always stores a :class:`~gat.pras.results.AssessResult`
        on the scenario so :meth:`lole` / :meth:`eue` / :meth:`query` work
        afterwards, even when ``"shortfall"`` was not requested.

        Parameters
        ----------
        samples:
            Monte Carlo replications (chronological year-samples).
        seed:
            RNG seed. Sample ``s`` uses stream ``seed + s * 104729``.
        results:
            Ordered names of traces to return. Supported values:
            ``"shortfall"``, ``"flow"``, ``"storage_energy"``.
        """
        collect = tuple(dict.fromkeys(list(results) + ["shortfall"]))
        self._result = sequential_monte_carlo(
            self.system, samples=samples, seed=seed, results=collect
        )
        unpacked = self._result.as_tuple(results)
        if len(unpacked) == 1:
            return unpacked[0]
        return unpacked

    @property
    def result(self) -> AssessResult:
        if self._result is None:
            raise RuntimeError(
                "No assessment has been run yet; call assess(samples=..., seed=...)"
            )
        return self._result

    def lole(self, region: Optional[str] = None) -> float:
        """Loss of load expectation in hours (system-wide or one region)."""
        return self.result.lole(region)

    def eue(self, region: Optional[str] = None) -> float:
        """Expected unserved energy in MWh (system-wide or one region)."""
        return self.result.eue(region)

    def lolp(self) -> float:
        """Fraction of samples that observed at least one shortfall hour."""
        return self.result.lolp()

    def shortfall(self, group_by: GroupBy = None):
        """Mean shortfall as a DataFrame, optionally grouped.

        ``group_by`` may be ``None`` (hourly system totals), ``"region"``,
        ``"month"``, ``"timestep"``, or a list of those. ``"gen_area"`` is
        accepted as an alias for ``"region"``.
        """
        return self.result.shortfall_frame(group_by)

    def query(self, metric: str, group_by: GroupBy = None):
        """Query a collected metric as a DataFrame.

        Parameters
        ----------
        metric:
            ``"shortfall"``, ``"eue"``, ``"lole"``, ``"flow"``, or
            ``"storage_energy"``.
        group_by:
            See :meth:`shortfall`.
        """
        return self.result.query(metric, group_by=group_by)

    # ------------------------------------------------------------------
    # plotting (optional matplotlib; Meridian owns interactive UI)
    # ------------------------------------------------------------------

    @property
    def plot(self) -> "PrasPlotter":
        if self._plotter is None:
            self._plotter = PrasPlotter(self)
        return self._plotter

    def __repr__(self) -> str:
        n_g = self.system.n_generators
        n_s = self.system.n_storages
        n_r = self.system.n_regions
        assessed = "assessed" if self._result is not None else "not assessed"
        src = self.path or self.system.name or "<in-memory>"
        return (
            f"PrasScenario({src!r}, regions={n_r}, generators={n_g}, "
            f"storages={n_s}, {assessed})"
        )


class PrasPlotter:
    """Thin matplotlib wrappers for RA metrics. Interactive UI is Meridian."""

    def __init__(self, scenario: PrasScenario) -> None:
        self.scenario = scenario

    def _axes(self, ax=None):
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise ImportError(
                "PrasScenario.plot requires matplotlib. "
                'Install the plots extra: pip install "nlr-gat[pras,plots]"'
            ) from exc
        if ax is None:
            _, ax = plt.subplots()
        return ax

    def lole(self, group_by: str = "month", ax=None):
        """Bar plot of LOLE by month (default) or region."""
        ax = self._axes(ax)
        frame = self.scenario.shortfall(group_by=group_by)
        col = "lole_hours" if "lole_hours" in frame.columns else frame.columns[0]
        frame[col].plot(kind="bar", ax=ax, color="#C44E52")
        ax.set_ylabel("LOLE (hours)")
        ax.set_title("Loss of load expectation")
        return ax

    def eue(self, group_by: str = "month", ax=None):
        """Bar plot of EUE by month (default) or region."""
        ax = self._axes(ax)
        frame = self.scenario.shortfall(group_by=group_by)
        col = "eue_mwh" if "eue_mwh" in frame.columns else frame.columns[0]
        frame[col].plot(kind="bar", ax=ax, color="#4C72B0")
        ax.set_ylabel(f"EUE ({self.scenario.system.energy_unit})")
        ax.set_title("Expected unserved energy")
        return ax

    def shortfall(self, ax=None):
        """Hourly mean system shortfall (MW)."""
        ax = self._axes(ax)
        frame = self.scenario.shortfall()
        col = "shortfall_mw" if "shortfall_mw" in frame.columns else frame.columns[0]
        frame[col].plot(ax=ax, color="#8172B2")
        ax.set_ylabel(f"Shortfall ({self.scenario.system.power_unit})")
        ax.set_title("Mean shortfall")
        return ax
