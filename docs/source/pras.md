# PRAS resource adequacy

GAT reads [PRAS](https://github.com/NatLabRockies/PRAS) **results**. It
does not run Sequential Monte Carlo and it does not call Julia.

Run the assessment in PRAS.jl, export with `PRASFiles.saveshortfall`,
then load the JSON in GAT — the same split as Sienna (PowerSimulations.jl
writes the h5, GAT reads it).

```julia
using PRAS

sys = SystemModel("rts_gmlc.pras")
shortfall, = assess(sys, SequentialMonteCarlo(samples=1000, seed=1), Shortfall())
PRASFiles.saveshortfall(shortfall, sys, "exports/")
```

That writes `exports/<timestamp>/pras_results.json`.

## Install

```bash
pip install "nlr-gat[pras]"
```

Add `plots` for the matplotlib helpers:

```bash
pip install "nlr-gat[pras,plots]"
```

## Load results

```python
from gat.scenariohandlers import PrasScenario

scenario = PrasScenario("exports/30-Aug-26-12-0-0/pras_results.json")
# or the directory that contains pras_results.json:
scenario = PrasScenario("exports/30-Aug-26-12-0-0")

print(scenario.lole())          # hours / horizon
print(scenario.eue())           # MWh / horizon
print(scenario.neue())
print(scenario.lole("Region A"))
print(scenario.shortfall(group_by="region"))
print(scenario.query("shortfall", group_by=["gen_area"]))
```

## Metrics

| Method | Meaning |
|---|---|
| `lole()` / `lole(region)` | Loss of load expectation (hours) |
| `eue()` / `eue(region)` | Expected unserved energy (MWh) |
| `neue()` / `neue(region)` | Normalized EUE |
| `shortfall(group_by=...)` | Mean shortfall DataFrame (`region`, `timestep`, or both) |
| `query(metric, group_by=...)` | Same grouping for `shortfall`, `eue`, `lole`, `neue` |

`group_by="gen_area"` is accepted as an alias for `region`. Standard
errors from the export are included on regional frames as `*_stderror`.

The `.pras` HDF5 file is the **system model** (inputs), not the
assessment results. `gat.pras.SystemModel.from_pras` can still read it
if you need load/capacity metadata; `PrasScenario` itself only accepts
the JSON export.

Interactive visualization stays in Meridian. `scenario.plot.lole()`,
`.eue()`, `.shortfall()` return matplotlib axes for notebooks.
