"""PRAS resource-adequacy *results* handler.

``PrasScenario`` reads the JSON export written by Julia PRAS
(``PRASFiles.saveshortfall`` → ``pras_results.json``). It does **not**
run Sequential Monte Carlo and does **not** call Julia. GAT's job here
is the same as for Sienna and PLEXOS: load someone else's simulation
output and hand back dataframes.

Example
-------

.. code-block:: python

    from gat.scenariohandlers import PrasScenario

    scenario = PrasScenario("path/to/pras_results.json")
    print(scenario.lole())   # hours / horizon
    print(scenario.eue())    # MWh / horizon
    print(scenario.shortfall(group_by="region"))
    print(scenario.query("shortfall", group_by=["gen_area"]))
"""

from __future__ import annotations

import os
from typing import Optional, Union

from gat.pras.results import GroupBy, ShortfallExport, load_shortfall


class PrasScenario:
    """Load a PRAS shortfall export.

    Parameters
    ----------
    path:
        A ``pras_results.json`` file, or a directory that contains one
        (the folder ``PRASFiles.saveshortfall`` writes).
    """

    _expected_model_type = "pras"

    def __init__(self, path: Union[str, os.PathLike]) -> None:
        self.path = os.path.expanduser(str(path))
        self.results: ShortfallExport = load_shortfall(self.path)
        self._plotter = None

    def lole(self, region: Optional[str] = None) -> float:
        """Loss of load expectation in hours (system-wide or one region)."""
        return self.results.lole_value(region)

    def eue(self, region: Optional[str] = None) -> float:
        """Expected unserved energy in MWh (system-wide or one region)."""
        return self.results.eue_value(region)

    def neue(self, region: Optional[str] = None) -> float:
        """Normalized EUE (system-wide or one region)."""
        return self.results.neue_value(region)

    def shortfall(self, group_by: GroupBy = None):
        """Mean shortfall as a DataFrame.

        ``group_by`` may be ``None`` (hourly system totals), ``"region"``,
        ``"timestep"``, or ``["region", "timestep"]``. ``"gen_area"`` is
        accepted as an alias for ``"region"``.
        """
        return self.results.shortfall_frame(group_by)

    def query(self, metric: str, group_by: GroupBy = None):
        """Query a collected metric as a DataFrame.

        Parameters
        ----------
        metric:
            ``"shortfall"``, ``"eue"``, ``"lole"``, or ``"neue"``.
        group_by:
            See :meth:`shortfall`.
        """
        return self.results.query(metric, group_by=group_by)

    @property
    def plot(self) -> "PrasPlotter":
        if self._plotter is None:
            self._plotter = PrasPlotter(self)
        return self._plotter

    def __repr__(self) -> str:
        src = self.results.path or self.path
        n_r = len(self.results.regions)
        return (
            f"PrasScenario({src!r}, regions={n_r}, "
            f"samples={self.results.num_samples}, "
            f"lole={self.results.lole.mean:g}, eue={self.results.eue.mean:g})"
        )


class PrasPlotter:
    """Thin matplotlib wrappers for exported RA metrics."""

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

    def lole(self, ax=None):
        ax = self._axes(ax)
        frame = self.scenario.shortfall(group_by="region")
        frame["lole"].plot(kind="bar", ax=ax, color="#C44E52")
        ax.set_ylabel("LOLE (hours)")
        ax.set_title("Loss of load expectation")
        return ax

    def eue(self, ax=None):
        ax = self._axes(ax)
        frame = self.scenario.shortfall(group_by="region")
        frame["eue"].plot(kind="bar", ax=ax, color="#4C72B0")
        ax.set_ylabel(f"EUE ({self.scenario.results.energy_unit})")
        ax.set_title("Expected unserved energy")
        return ax

    def shortfall(self, ax=None):
        ax = self._axes(ax)
        frame = self.scenario.shortfall()
        col = (
            "shortfall_mean" if "shortfall_mean" in frame.columns else frame.columns[0]
        )
        frame[col].plot(ax=ax, color="#8172B2")
        ax.set_ylabel(f"Shortfall ({self.scenario.results.power_unit})")
        ax.set_title("Mean shortfall")
        return ax
