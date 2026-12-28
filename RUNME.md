# Manufacturing Root Cause Analysis – How to Run

## Prerequisites

- A Databricks workspace with Unity Catalog and **serverless compute** for notebooks and jobs.
- Permission to create a schema (and optionally a catalog), register models in Unity Catalog, and create Model Serving endpoints.

No cluster, init script or system packages are needed. Each notebook installs its few extra Python packages with `%pip` on top of the serverless environment (version 6). `pygraphviz` 2.x includes the Graphviz libraries, so the causal graphs render on serverless without `apt-get`.

## Run the notebooks

1. Clone this repository into a Databricks [Git folder](https://docs.databricks.com/aws/en/repos/).
2. Open each notebook, attach it to **Serverless**, and run the notebooks in order:

| Notebook | What it does | Creates |
|----------|--------------|---------|
| `00_introduction` | Background on causal AI for root cause analysis | – |
| `01_causal_graph` | Generates the production-line data and defines the causal graph | Table `<catalog>.<schema>.data_manufacturing`, MLflow experiment |
| `02_causal_modeling` | Fits a structural causal model (DoWhy) and registers it | UC model `<catalog>.<schema>.manufacturing_rca` with alias `champion` |
| `03_offline_analysis` | Attributes single defects and a drop in quality to root causes | – |
| `04_online_analysis` | Serves the model for real-time attribution, then deletes the endpoint | Model Serving endpoint (temporary) |
| `05_appendix` | Causal discovery with `causal-learn`; SHAP on a correlational model | – |

### Widgets

| Widget | Default | Notebooks |
|--------|---------|-----------|
| `catalog` | `causal_solacc_<first name>` | all |
| `schema` | `rca` | all |
| `experiment_name` | `rca_manufacturing` (in your home folder) | `01`, `02` |
| `endpoint_name` | `manufacturing_rca_<first name>` | `04` |

The notebooks create the catalog and schema if they don't exist. If you can't create catalogs, set `catalog` to an existing catalog you can create schemas in.

## Run everything as one job (optional)

The repository includes a [Declarative Automation Bundle](https://docs.databricks.com/aws/en/dev-tools/bundles/) with a serverless job that runs notebooks `01`–`05`:

```bash
databricks bundle deploy --profile <profile> --var catalog=<catalog>
databricks bundle run manufacturing_rca --profile <profile>
```

Other variables: `schema`, `experiment_name`, `endpoint_name`. Remove the job again with `databricks bundle destroy`.

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `Unity Catalog <catalog> does not exist` | Set the `catalog` widget (or `--var catalog=...`) to an existing catalog. |
| `Run the previous notebook: 01_causal_graph` | `02` loads the causal graph from the latest `causal_graph` run in the same experiment; run `01` first with the same `experiment_name`. |
| Endpoint creation times out | Creating a Model Serving endpoint can take 10–20 minutes the first time. Re-run the cell; it updates the existing endpoint. |
