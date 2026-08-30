# PRAS

PRAS writes two kinds of files:

- **`.pras`** — HDF5 *system model* (inputs: regions, generators, storage,
  interfaces). Optional; `gat.pras.SystemModel.from_pras` reads it.
- **`pras_results.json`** — shortfall *results* from
  `PRASFiles.saveshortfall`. This is what `PrasScenario` loads.

```{eval-rst}
.. automodule:: gat.pras.results
    :members:
    :noindex:

```
