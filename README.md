<img src=https://raw.githubusercontent.com/databricks-industry-solutions/.github/main/profile/solacc_logo.png width="600px">

[![Databricks](https://img.shields.io/badge/Databricks-Solution_Accelerator-FF3621?style=for-the-badge&logo=databricks)](https://databricks.com)
[![Serverless](https://img.shields.io/badge/Compute-Serverless-00A1C9?style=for-the-badge)](https://docs.databricks.com/aws/en/compute/serverless/)
[![Unity Catalog](https://img.shields.io/badge/Unity_Catalog-Enabled-00A1C9?style=for-the-badge)](https://docs.databricks.com/en/data-governance/unity-catalog/index.html)

## Business Problem
Root cause analysis is critical in manufacturing for identifying and addressing the underlying factors that lead to defects, inefficiencies, and failures. By pinpointing the true sources of problems, manufacturers can implement targeted solutions to prevent recurrence, enhance product quality, reduce waste, and improve operational efficiency.

Traditional correlation-based machine learning techniques, which many companies rely on, face significant limitations in root cause analysis due to their inability to capture causality. These methods often fail to differentiate true root causes from symptoms, oversimplify complex manufacturing processes into tabular data, and neglect the manufacturing process flow. As a result, they risk producing misleading conclusions.

Causal machine learning addresses these challenges by modeling cause-and-effect relationships within complex production processes, moving beyond simple correlations. Leveraging domain knowledge, often represented as knowledge graphs, it captures causal relationships among key variables in manufacturing. This approach enables a clearer distinction between root causes and symptoms, allowing for more accurate identification of issues and their origins.

In this series of notebooks, we demonstrate how causal machine learning techniques can be applied to perform root cause analysis in manufacturing. Using a fictitious scenario where we manage a production line, we explore how various factors affect the quality of processed products, providing a practical introduction to this powerful technique.

## Reference Architecture

<img src='images/manufacturing-process-A.png' width=800>

## Getting Started

Clone this repository into a Databricks [Git folder](https://docs.databricks.com/aws/en/repos/), attach the notebooks to **serverless compute**, and run them in order:

| Notebook | What it does |
|----------|--------------|
| `00_introduction` | Background on causal AI for root cause analysis |
| `01_causal_graph` | Generates the production-line data and defines the causal graph with domain knowledge |
| `02_causal_modeling` | Fits a structural causal model with DoWhy and registers it in Unity Catalog |
| `03_offline_analysis` | Attributes individual defects and a drop in quality to their root causes |
| `04_online_analysis` | Serves the causal model on a Model Serving endpoint for real-time root cause attribution |
| `05_appendix` | Causal discovery with `causal-learn`, and why correlation-based explanations (SHAP) fall short |

Each notebook has `catalog` and `schema` widgets (defaults: `causal_solacc_<first name>` / `rca`). See [RUNME.md](./RUNME.md) for details, including how to run all notebooks as one job.

## Authors

<ryuta.yoshimatsu@databricks.com>, <homayoon.moradi@databricks.com>

## Project support 

Please note the code in this project is provided for your exploration only, and are not formally supported by Databricks with Service Level Agreements (SLAs). They are provided AS-IS and we do not make any guarantees of any kind. Please do not submit a support ticket relating to any issues arising from the use of these projects. The source in this project is provided subject to the Databricks [License](./LICENSE.md). All included or referenced third party libraries are subject to the licenses set forth below.

Any issues discovered through the use of this project should be filed as GitHub Issues on the Repo. They will be reviewed as time permits, but there are no formal SLAs for support. 

## License

&copy; 2025 Databricks, Inc. All rights reserved. The source in this notebook is provided subject to the Databricks License [https://databricks.com/db-license-source].  All included or referenced third party libraries are subject to the licenses set forth below.

| library                                | description             | license    | source                                              |
|----------------------------------------|-------------------------|------------|-----------------------------------------------------|
| Graphviz | An open source graph visualization software | Common Public License Version 1.0 | https://graphviz.org/download/
| pygraphviz | A Python interface to the Graphviz graph layout and visualization package | BSD | https://pypi.org/project/pygraphviz/
| networkx | A Python package for the creation, manipulation, and study of the structure, dynamics, and functions of complex networks. | BSD | https://pypi.org/project/networkx/
| dowhy | A Python library for causal inference that supports explicit modeling and testing of causal assumptions | MIT | https://pypi.org/project/dowhy/
| causal-learn | A python package for causal discovery that implements both classical and state-of-the-art causal discovery algorithms, which is a Python translation and extension of Tetrad. | MIT | https://pypi.org/project/causal-learn/
| shap | A unified approach to explain the output of any machine learning model | MIT | https://pypi.org/project/shap/
