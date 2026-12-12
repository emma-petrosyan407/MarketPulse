# Validation scope

Local evidence recorded on 12 December 2026. These are results on the author's prepared macOS environment (Python 3.14.7), not CI results from a clean GitHub checkout.

| Verification | Observed result |
| --- | --- |
| Source inventory | 69 Python files at integration check; no syntax errors |
| Report inventory | 229 expected, none missing or empty at integration check |
| Analytical pytest | 82 passed, 5 warnings |
| Economics checks | PASS |
| Streamlit smoke | 9 of 9 pages passed |
| DataLens export | 4 of 4 locally regenerated CSVs byte-matched existing local exports |
| Overall integration verification | PASS, 5 checks |
| Selected report replay | PASS, 5 modules |
| Replayed outputs | 18 byte-identical reports or documents; 5 figures regenerated |

The replay covered customer segmentation, survival, retention economics and regeneration of the customer and logistics intelligence cards. Figure identity was not checked.

The five pytest warnings did not fail the suite. A local warning audit identified a Pandas4Warning category; the full set of warning messages and any future compatibility changes still need review.

## How to verify

With the original prepared reports, from the project root:

```bash
python -m src.integration_audit
python -m src.analytics_pipeline --mode verify
python -m src.reproducibility_check
```

The inventory is a local baseline, not a fixed independent benchmark. The current verification orchestration checks subprocess exit codes; the recorded successful run additionally showed `MATCH` on all four export comparisons. Recheck these lines for any later run. It does not certify every artifact's numerical content.

## Not verified

- Complete rebuild starting with a clean database and newly downloaded raw files.
- All model retraining and output reproduction across environments.
- Installation into a clean environment from the release dependency file.
- Every dashboard filter combination or browser rendering condition.
- DataLens cloud data synchronization, widget links and all selector relationships.
- Actual business intervention effect or production model approval.
- Comprehensive secret scanning or source-data redistribution rights.

No raw data, individual forecasts, full local logs or absolute filesystem paths are included in this validation summary.
