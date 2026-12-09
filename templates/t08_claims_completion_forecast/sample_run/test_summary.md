# Test summary - t08_claims_completion_forecast

pytest: **26 passed**, 0 failed, 0 errors, 0 skipped, 0 xfailed (exit 0, 4.9 s)

| test file | passed | failed/error | skipped/xfail | seconds |
|---|---|---|---|---|
| `claims_completion_forecast/methods.py` | 1 | 0 | 0 | 0.01 |
| `tests/test_t08_completion.py` | 13 | 0 | 0 | 2.05 |
| `tests/test_t08_forecast_checks_sql.py` | 12 | 0 | 0 | 1.49 |

selftest (`python run.py --selftest`, exit 0):

```
PASS  triangle: Feb lag 2 is in the future (NaN), not 0
PASS  f0 = (80 + 90) / (50 + 60) = 1.5455
PASS  f1 = 100 / 80 = 1.25
PASS  Mar ultimate (CL) = 40 x 1.5455 x 1.25 = 77.27
PASS  Mar ultimate (BF) = 40 + 120 x (1 - 1/1.9318)
PASS  Jan fully developed: IBNR 0
```
