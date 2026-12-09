# Test summary - t10_causal_impact_evaluation

pytest: **22 passed**, 0 failed, 0 errors, 0 skipped, 0 xfailed (exit 0, 14.7 s)

| test file | passed | failed/error | skipped/xfail | seconds |
|---|---|---|---|---|
| `causal_impact_evaluation/methods.py` | 1 | 0 | 0 | 0.00 |
| `tests/test_t10_checks.py` | 5 | 0 | 0 | 0.05 |
| `tests/test_t10_designs.py` | 16 | 0 | 0 | 9.86 |

selftest (`python run.py --selftest`, exit 0):

```
PASS  2x2 DiD = (3 + 3)/2 - (1 + 1)/2 = 2
PASS  Durbin-Watson of alternating residuals = 3
PASS  naive difference of a 2-row toy
PASS  no-confounding data: AIPW ~ true effect -2
```
