# Test summary - t03_predictive_risk_stratification

pytest: **11 passed**, 0 failed, 0 errors, 0 skipped, 0 xfailed (exit 0, 2.9 s)

| test file | passed | failed/error | skipped/xfail | seconds |
|---|---|---|---|---|
| `tests/test_t03_methods.py` | 11 | 0 | 0 | 0.37 |

selftest (`python run.py --selftest`, exit 0):

```
PASS  EPV = min(class) / predictors
PASS  AUC better than chance on synthetic data
PASS  Tier 1 is exactly 5% of members
PASS  recalibration hits the target rate
PASS  separation detected
```
