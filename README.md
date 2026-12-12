# MarketPulse
### Marketplace Growth & Decision Intelligence

An independent economics and data analytics portfolio project studying the historical Brazilian Olist marketplace. MarketPulse connects data engineering, business intelligence, statistical inference, predictive modeling and scenario-based resource allocation.

**Business question:** Where should a marketplace allocate limited resources across seller acquisition, customer retention and logistics, and how much confidence should it place in the underlying evidence?

> Research prototype, not a production decision system. All financial intervention effects are hypothetical. The study is independent and was not commissioned by Olist.

## Executive snapshot

| Metric | Historical result |
| --- | ---: |
| Orders in logistics observation scope | 99,421 |
| Matched merchandise GMV | BRL 13,208,504.49 |
| Average matched merchandise order value | BRL 137.00 |
| On-time delivery among evaluable orders | 93.28% (89,936 / 96,411) |
| Unique customers in the eligible RFM population | 93,358 |
| Observed later-day repeat customers | 2,015 (2.16%) |
| Marketing leads / observed deals | 8,000 / 842 |
| Leads converted within 90 days | 691 (8.64%) |

These populations have different eligibility rules. GMV is merchandise value, not platform revenue or profit. Dates, filters and denominators matter.

## Selected findings

- **Acquisition:** paid and organic search have almost identical observed 90-day conversion rates (9.46% and 9.45%). Without acquisition costs and causal evidence, conversion alone cannot establish which channel deserves more budget.
- **Retention:** observed later-day repeat purchases are rare. The repeat prediction model has limited discrimination (pooled temporal holdout ROC-AUC about 0.531); retention campaigns require randomized evaluation.
- **Logistics:** interstate shipments show higher observed delay rates (8.07% vs 4.52% within state). Adjusted regression associates late delivery with roughly two fewer review-rating points; this is not a causal estimate.
- **Risk prediction:** logistic regression reached a pooled temporal holdout ROC-AUC of 0.718 and Lift@10% of 2.57 for unconfirmed on-time delivery. This measures risk ranking, not intervention effectiveness.
- **Decision support:** in an illustrative logistics scenario, selective positive-expected-value allocation produced a retrospective scenario value of BRL +265.50 versus BRL +50.00 for full risk-ranked allocation. These are modeled values, not realized savings.

See [Business case](docs/BUSINESS_CASE.md) for definitions, assumptions, and limitations.

## Architecture

```mermaid
flowchart TD
    A[Olist commerce and marketing CSVs] --> B[Python ETL and quality checks]
    I[IBGE regional data] --> C[PostgreSQL: raw, core, mart, audit]
    B --> C
    C --> D[Analytics: statistics, econometrics, survival]
    C --> E[Temporal prediction and diagnostics]
    D --> F[Scenario economics and optimization]
    E --> F
    D --> G[CSV and JSON reports]
    E --> G
    F --> G
    G --> H[Streamlit: nine analytical pages]
    G --> J[Four aggregate CSV exports]
    J --> K[DataLens BI dashboard]
    G --> L[Validation and selected reproducibility replay]
```

## Analytical components

| Area | Methods and outputs |
| --- | --- |
| Data engineering | PostgreSQL schemas and analytical marts; integrity, quality and reconciliation checks |
| Marketing and sellers | Acquisition funnel, fixed-horizon activation, channel GMV, time-to-event analysis |
| Regional economics | IBGE GDP and population indicators, regional associations and exploratory opportunity rankings |
| Seller value | Fixed-horizon GMV, zero-heavy and two-part models, temporal baselines and error analysis |
| Customers | Cohorts, RFM, ABC/Lorenz/Gini, clustering, survival, fixed-horizon repeat and GMV |
| Logistics | Delivery timing and SLA, regional flows, review regressions, temporal risk prediction and calibration |
| Decision intelligence | Scenario economics, constrained allocation, sensitivity, Monte Carlo, CVaR and robust strategies |
| BI | Streamlit and Plotly; aggregate exports for a separate DataLens dashboard |

## Dashboards

**Streamlit** is the primary research interface: Overview, Marketing, Sellers, Regions, Customers, Logistics, Decision Lab, Model Performance and Data Quality. It consumes saved reports rather than fitting models on each page load.

**DataLens** is a separate BI view: four KPI indicators, eight analytical charts and date/channel/state selectors. The underlying four CSV tables use different aggregation grains. Channel and state filters must not be interpreted as global filters on the entire study. Cloud widget links and final selector relationships have not been independently audited.

## Validation

Local checks recorded on 12 December 2026:

| Check | Result |
| --- | --- |
| Analytical pytest suite | 82 passed; 5 warnings |
| Streamlit basic page smoke checks | 9/9 passed |
| Economics checks | PASS |
| Local aggregate BI export comparison | 4/4 exact matches |
| Selected report-only replay | 5 modules; 18 byte-identical outputs; 5 figures regenerated |
| Full integration verification | 5/5 stages passed |

The verification used existing local reports. A clean PostgreSQL rebuild, a complete model retraining run, clean-environment installation and exhaustive browser interactions have not been demonstrated. See [Validation scope](docs/VALIDATION.md).

## Getting started

The project was tested locally with Python 3.14.7 and PostgreSQL. The current dependency file records versions from that environment; compatibility on other systems has not been validated.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
cp .env.example .env
```

Fill in your own PostgreSQL configuration in `.env` locally. Never commit it.

This source-oriented release excludes raw datasets, row-level derived reports, model artifacts and local credentials. A fresh clone will therefore not immediately reproduce every chart or integration test. The dashboard and test suite require the corresponding saved reports.

For existing prepared local artifacts:

```bash
python -m src.integration_audit
python -m src.analytics_pipeline --mode verify
python -m src.reproducibility_check
python -m streamlit run dashboard/marketpulse_dashboard.py
```

See the [runbook](docs/RUNBOOK.md) for prerequisites, execution boundaries and the analytical module map.

## Repository layout

```text
src/         Data loading, analytics, prediction, optimization, validation
sql/         PostgreSQL schema, analytical marts and analytical queries
dashboard/   Streamlit UI, geographic tools, aggregate BI exports and smoke tests
tests/       Automated analytical checks
docs/        Methodology, business case and execution notes
```

## Data sources

- Olist Brazilian E-Commerce Public Dataset: [Kaggle source](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).
- Olist Marketing Funnel: [Kaggle source](https://www.kaggle.com/datasets/olistbr/marketing-funnel-olist).
- IBGE (Brazilian Institute of Geography and Statistics): [official source](https://www.ibge.gov.br/), regional economic statistics and geographic boundaries.

Obtain data from the original providers and review their applicable terms before redistribution. No ownership of the source datasets is claimed.

## Methodology cards

- [Activation model](docs/activation_model_card.md)
- [Seller GMV model](docs/gmv_model_card.md)
- [Customer intelligence](docs/customer_intelligence_card.md)
- [Logistics intelligence](docs/logistics_intelligence_card.md)
- [Decision engine](docs/decision_engine_card.md)

## Project status

Independent research and portfolio prototype. Statistical associations are not necessarily causal; predictive scores do not estimate treatment uplift. The scenario assumptions and model limitations are documented to support critical review, not production deployment.
