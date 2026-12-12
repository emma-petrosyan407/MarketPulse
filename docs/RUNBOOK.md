# Local runbook

## Prerequisites

- Python 3.14.7 is the observed local version; other versions are not certified.
- PostgreSQL with a database named `marketpulse`, accessible using the local environment configuration.
- Olist commerce CSVs, Olist marketing funnel CSVs, and IBGE historical regional inputs from their providers.
- The original generated reports for dashboard, integration and replay commands.

Run commands from the repository root. Create a virtual environment and install `requirements.txt`; run `python -m pip check`. Copy `.env.example` to `.env` and set your own values. Consult `src/config.py` and `src/database.py` for actual input paths and connection behavior. Never publish `.env`.

## Existing prepared environment: safe verification

```bash
python -m src.integration_audit
python -m src.analytics_pipeline --mode plan
python -m src.analytics_pipeline --mode verify
python -m src.reproducibility_check
```

These workflows inspect or replay existing local artifacts. They write new local audit summaries and logs. They do not rebuild the database or train all models. Some tests depend on local data and reports, so a source-only clone will not pass the full suite until prerequisites are prepared.

The integration audit must exist before `--mode verify`. The replay compares selected saved inputs and outputs, not the complete pipeline.

## Data preparation and ETL boundaries

The original ETL entry point is `python -m src.pipeline --mode check` or `--mode load`. Check mode requires an existing correctly configured database and can record quality-monitoring results in audit tables. Load mode modifies the database and is intended for an empty, already initialized schema. Do not run load mode on an existing research database.

Schema sources include `sql/00_database_schema.sql`, `sql/09_create_marketing_tables.sql`, and `sql/10_create_analytical_marts.sql`. Regional, customer and logistics extensions are separate. Review each SQL file for dependencies and DDL before execution. In particular, `sql/21_create_logistics_marts_v2.sql` is the newer logistics mart definition; do not blindly run both logistics versions. `src/prepare_ibge.py` and `src/load_ibge.py` require prepared source inputs.

The exact clean-database bootstrap, source file placement and end-to-end ordering have not been verified from a new clone. Do not use this section as an unattended migration script. Work against a disposable database when validating the rebuild.

## Analytical module map

This map groups existing entry points for inspection and targeted reruns. It is not a validated full dependency DAG or a command to rerun all modules.

| Block | Entry points / related modules |
| --- | --- |
| Data quality and commercial base | `src.pipeline`, `src.quality_checks`, `src.marketing_quality`, `src.audit_marketing` |
| Marketing and seller activation | `src.statistical_analysis`, `src.activation_model`, `src.activation_prediction`, `src.activation_horizons`, `src.walk_forward_validation`, `src.survival_analysis` |
| Activation diagnostics | `src.prediction_diagnostics`, `src.model_calibration`, `src.prediction_error_analysis`, `src.prediction_uncertainty`, `src.prediction_model_card` |
| Regional | `src.regional_analysis`, `src.regional_econometrics`, `src.regional_opportunity` |
| Seller value | `src.seller_commercial_dataset`, `src.gmv_distribution`, `src.channel_commercial_value`, `src.gmv_baselines`, `src.gmv_econometrics`, `src.gmv_two_part_model`, `src.gmv_prediction_diagnostics`, `src.gmv_model_readiness`, `src.gmv_model_card` |
| Allocation | `src.decision_parameters`, `src.resource_allocation`, `src.allocation_risk`, `src.allocation_sensitivity`, `src.robust_allocation`, `src.growth_strategy`, `src.decision_engine_card` |
| Customers | `src.customer_analytics`, `src.customer_segmentation`, `src.customer_clustering`, `src.customer_survival`, `src.customer_repeat_prediction`, `src.customer_value`, `src.customer_retention_economics`, `src.customer_intelligence_card` |
| Logistics | `src.logistics_analytics`, `src.logistics_econometrics`, `src.logistics_risk_prediction`, `src.logistics_risk_diagnostics`, `src.logistics_decision`, `src.logistics_intelligence_card` |

Most analytical scripts run as `python -m src.<module>` from the root and can overwrite their outputs. Review required tables, inputs, outputs and scenario assumptions before running a module. Preserve a copy of existing reports when comparing results. SQL files named `12_marketing_channel_analysis.sql` and `13_seller_activation_analysis.sql` also form part of the historical analysis.

## Streamlit and DataLens

```bash
python dashboard/check_economics.py
python dashboard/check_dashboard.py
python -m streamlit run dashboard/marketpulse_dashboard.py
```

The dashboard reads saved reports. Region boundary preparation, if needed, uses `python dashboard/regional_map.py` and requires network access to IBGE with TLS verification enabled.

For DataLens:

```bash
python dashboard/export_datalens.py
```

This creates aggregate CSVs in `dashboard/datalens_exports/`. Upload them manually into a file connection in DataLens and create a separate dataset for each grain (month, state, acquisition channel, RFM segment). No automatic cloud publishing is implemented. Form ratios from summed numerators and denominators. A date selector applies to the monthly dataset only; channel and state selectors apply to their corresponding datasets.

## Publication boundary

Exclude credentials, virtual environments, raw data, individual-level outputs, local logs, model binaries and temporary reports from Git. Before redistributing any data or screenshots, review dataset terms and privacy. The repository is a source-oriented research release, not a packaged production service.
