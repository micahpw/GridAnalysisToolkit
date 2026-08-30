"""Resource-adequacy result containers and metric helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional, Sequence, Union

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .system import SystemModel

EPS = 1e-9
GroupBy = Union[str, Sequence[str], None]


@dataclass
class ShortfallResult:
    """Per-sample, per-timestep, per-region unserved power (MW)."""

    data: np.ndarray  # (samples, timesteps, regions)
    region_names: list[str]
    timestamps: pd.DatetimeIndex
    timestep_hours: float
    samples: int
    seed: int

    @property
    def shape(self):
        return self.data.shape

    def to_frame(self) -> pd.DataFrame:
        """Mean shortfall (MW) indexed by timestamp, columns = regions."""
        mean = self.data.mean(axis=0)
        return pd.DataFrame(mean, index=self.timestamps, columns=self.region_names)

    def lole(self, region: Optional[str] = None) -> float:
        """Expected hours with unserved energy, system-wide or per region."""
        dt = self.timestep_hours
        if region is None:
            sys_sf = self.data.sum(axis=2)
            return float((sys_sf > EPS).mean(axis=0).sum() * dt)
        idx = self.region_names.index(region)
        return float((self.data[:, :, idx] > EPS).mean(axis=0).sum() * dt)

    def eue(self, region: Optional[str] = None) -> float:
        """Expected unserved energy (MWh), system-wide or per region."""
        dt = self.timestep_hours
        if region is None:
            return float(self.data.sum(axis=2).mean(axis=0).sum() * dt)
        idx = self.region_names.index(region)
        return float(self.data[:, :, idx].mean(axis=0).sum() * dt)

    def lolp(self) -> float:
        """Fraction of samples with at least one shortfall period."""
        sys_sf = self.data.sum(axis=2)
        return float((sys_sf > EPS).any(axis=1).mean())


@dataclass
class AssessResult:
    """Bundle of traces produced by :func:`sequential_monte_carlo`."""

    system: "SystemModel"
    samples: int
    seed: int
    shortfall: np.ndarray
    flow: Optional[np.ndarray] = None
    storage_energy: Optional[np.ndarray] = None
    _shortfall_result: Optional[ShortfallResult] = field(default=None, repr=False)

    @property
    def shortfall_result(self) -> ShortfallResult:
        if self._shortfall_result is None:
            self._shortfall_result = ShortfallResult(
                data=self.shortfall,
                region_names=list(self.system.region_names),
                timestamps=self.system.timestamps,
                timestep_hours=self.system.timestep_hours,
                samples=self.samples,
                seed=self.seed,
            )
        return self._shortfall_result

    def lole(self, region: Optional[str] = None) -> float:
        return self.shortfall_result.lole(region)

    def eue(self, region: Optional[str] = None) -> float:
        return self.shortfall_result.eue(region)

    def lolp(self) -> float:
        return self.shortfall_result.lolp()

    def shortfall_frame(self, group_by: GroupBy = None) -> pd.DataFrame:
        return _group_shortfall(self, group_by)

    def query(self, metric: str, group_by: GroupBy = None) -> pd.DataFrame:
        metric = metric.lower()
        if metric in {"shortfall", "eue", "lole"}:
            return _group_shortfall(self, group_by, metric=metric)
        if metric == "flow":
            if self.flow is None:
                raise ValueError(
                    "flow was not collected; re-run assess(results=('flow',))"
                )
            return _group_flow(self, group_by)
        if metric in {"storage_energy", "storage", "soc"}:
            if self.storage_energy is None:
                raise ValueError(
                    "storage_energy was not collected; "
                    "re-run assess(results=('storage_energy',))"
                )
            return _group_storage(self, group_by)
        raise ValueError(
            f"unknown metric {metric!r}; expected shortfall, eue, lole, "
            "flow, or storage_energy"
        )

    def as_tuple(self, names: Sequence[str]) -> tuple:
        out = []
        for name in names:
            key = str(name).lower()
            if key == "shortfall":
                out.append(self.shortfall_result)
            elif key == "flow":
                out.append(self.flow)
            elif key in {"storage_energy", "storage"}:
                out.append(self.storage_energy)
            else:
                raise ValueError(f"unknown result name {name!r}")
        return tuple(out)


def _normalize_group_by(group_by: GroupBy) -> list[str]:
    if group_by is None:
        return []
    if isinstance(group_by, str):
        keys = [group_by]
    else:
        keys = list(group_by)
    alias = {
        "gen_area": "region",
        "area": "region",
        "regions": "region",
        "month": "month",
        "timestep": "timestep",
        "time": "timestep",
        "region": "region",
    }
    out = []
    for k in keys:
        mapped = alias.get(k.lower())
        if mapped is None:
            raise ValueError(
                f"unknown group_by key {k!r}; expected region, timestep, or month"
            )
        out.append(mapped)
    return out


def _group_shortfall(
    result: AssessResult, group_by: GroupBy, metric: str = "shortfall"
) -> pd.DataFrame:
    keys = _normalize_group_by(group_by)
    sf = result.shortfall  # (S, T, R)
    dt = result.system.timestep_hours
    regions = list(result.system.region_names)
    ts = result.system.timestamps
    mean_mw = sf.mean(axis=0)  # (T, R)
    eue_mwh = mean_mw * dt
    lole_step = (sf > EPS).mean(axis=0) * dt  # (T, R)

    if not keys:
        sys_mw = mean_mw.sum(axis=1)
        return pd.DataFrame(
            {
                "shortfall_mw": sys_mw,
                "eue_mwh": sys_mw * dt,
                "lole_hours": (sf.sum(axis=2) > EPS).mean(axis=0) * dt,
            },
            index=ts,
        )

    n_t, n_r = mean_mw.shape
    months = ts.month if "month" in keys else None
    if keys == ["region"]:
        rows = []
        for r, name in enumerate(regions):
            rows.append(
                {
                    "region": name,
                    "shortfall_mw": float(mean_mw[:, r].mean()),
                    "eue_mwh": float(eue_mwh[:, r].sum()),
                    "lole_hours": float(lole_step[:, r].sum()),
                }
            )
        return pd.DataFrame(rows).set_index("region")
    if keys == ["month"]:
        df = pd.DataFrame(
            {
                "month": months,
                "shortfall_mw": mean_mw.sum(axis=1),
                "eue_mwh": eue_mwh.sum(axis=1),
                "lole_hours": (sf.sum(axis=2) > EPS).mean(axis=0) * dt,
            }
        )
        return df.groupby("month", sort=True).sum(numeric_only=True)
    if "region" in keys and "timestep" in keys:
        records = []
        for t in range(n_t):
            for r, name in enumerate(regions):
                records.append(
                    {
                        "timestamp": ts[t],
                        "region": name,
                        "shortfall_mw": float(mean_mw[t, r]),
                        "eue_mwh": float(eue_mwh[t, r]),
                        "lole_hours": float(lole_step[t, r]),
                    }
                )
        return pd.DataFrame(records)
    if "region" in keys and "month" in keys:
        records = []
        for r, name in enumerate(regions):
            tmp = pd.DataFrame(
                {
                    "month": months,
                    "shortfall_mw": mean_mw[:, r],
                    "eue_mwh": eue_mwh[:, r],
                    "lole_hours": lole_step[:, r],
                }
            )
            grouped = tmp.groupby("month", sort=True).sum(numeric_only=True)
            grouped["region"] = name
            records.append(grouped.reset_index())
        return pd.concat(records, ignore_index=True)

    # default: timestep index, regional columns of the requested metric
    col = {"shortfall": mean_mw, "eue": eue_mwh, "lole": lole_step}[
        metric if metric in {"shortfall", "eue", "lole"} else "shortfall"
    ]
    return pd.DataFrame(col, index=ts, columns=regions)


def _group_flow(result: AssessResult, group_by: GroupBy) -> pd.DataFrame:
    flow = result.flow.mean(axis=0)  # (T, I)
    names = [
        f"{result.system.region_names[int(a)]}->{result.system.region_names[int(b)]}"
        for a, b in zip(result.system.interface_from, result.system.interface_to)
    ]
    return pd.DataFrame(flow, index=result.system.timestamps, columns=names)


def _group_storage(result: AssessResult, group_by: GroupBy) -> pd.DataFrame:
    soc = result.storage_energy.mean(axis=0)
    return pd.DataFrame(
        soc, index=result.system.timestamps, columns=list(result.system.stor_names)
    )
