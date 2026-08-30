# PRAS resource adequacy

GAT can load a [PRAS](https://github.com/NatLabRockies/PRAS) `.pras`
system and run Sequential Monte Carlo without Julia. The engine lives in
`gat.pras`; the user-facing handler is `PrasScenario`.

This is a Python reimplementation of the Sequential Monte Carlo
specification (two-state Markov outages, greedy multi-region transfer,
time-to-go storage dispatch). Results are **not** bit-identical to
PRAS.jl — the RNG is `numpy.random.PCG64`, and transfer is a greedy
pipe-and-bubble pass rather than MinCostFlows.jl. Use PRAS.jl when you
need the reference implementation; use `PrasScenario` when you want
resource-adequacy metrics in a Python / GAT workflow and CI.

Interactive visualization is intentionally not in GAT. Plot helpers
(`scenario.plot.lole()`, `.eue()`, `.shortfall()`) return matplotlib
axes for notebooks. The Meridian UI owns the workbench.

## Install

```bash
pip install "nlr-gat[pras]"
```

Add `plots` if you want the matplotlib helpers:

```bash
pip install "nlr-gat[pras,plots]"
```

## Assess a system

```python
from gat.scenariohandlers import PrasScenario

scenario = PrasScenario("example_data/pras/rts_gmlc.pras")
shortfall, flow = scenario.assess(
    samples=100,
    seed=1,
    results=("shortfall", "flow", "storage_energy"),
)

print(scenario.lole())  # hours / horizon
print(scenario.eue())   # MWh / horizon
print(scenario.shortfall(group_by="region"))
print(scenario.query("shortfall", group_by=["gen_area"]))
```

`assess` always retains shortfall internally, so `lole()` / `eue()` /
`shortfall()` / `query()` work after a run even if you only unpacked
`flow`.

In-memory systems (no HDF5) are supported for tests and synthetic
studies:

```python
from gat.pras import Generator, Region, SystemModel
from gat.scenariohandlers import PrasScenario

sys = SystemModel.build(
    regions=[Region("Island", load=80.0)],
    generators=[Generator("G1", "Island", capacity=100.0)],
    n_timesteps=24,
)
scenario = PrasScenario(system=sys)
scenario.assess(samples=10, seed=1)
```

## Metrics

| Method | Meaning |
|---|---|
| `lole()` / `lole(region)` | Expected hours with unserved energy |
| `eue()` / `eue(region)` | Expected unserved energy (MWh) |
| `lolp()` | Fraction of samples with at least one shortfall period |
| `shortfall(group_by=...)` | Mean shortfall DataFrame (`region`, `month`, `timestep`, or a list) |
| `query(metric, group_by=...)` | Same grouping for `shortfall`, `eue`, `lole`, `flow`, `storage_energy` |

`group_by="gen_area"` is accepted as an alias for `region`.

## Comparing with Sienna

`PrasScenario` is resource adequacy; `SiennaScenario` is production-cost
dispatch. They do not share a `BaseScenario` metric surface, so
`MultiScenario` will not align LOLE against generation mix. Compare them
on an equivalent system (for example RTS-GMLC) by loading the Sienna PCM
and the PRAS `.pras` separately and joining the summaries yourself —
LOLE/EUE from PRAS, curtailment/cost from Sienna.
