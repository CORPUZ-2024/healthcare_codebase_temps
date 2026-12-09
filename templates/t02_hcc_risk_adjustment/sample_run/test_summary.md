# Test summary - t02_hcc_risk_adjustment

pytest: **14 passed**, 0 failed, 0 errors, 0 skipped, 0 xfailed (exit 0, 1.8 s)

| test file | passed | failed/error | skipped/xfail | seconds |
|---|---|---|---|---|
| `tests/test_t02_checks.py` | 4 | 0 | 0 | 0.19 |
| `tests/test_t02_methods.py` | 10 | 0 | 0 | 0.50 |

selftest (`python run.py --selftest`, exit 0):

```
PASS  LAB diagnosis excluded
PASS  hierarchy keeps DIAB_CC and CKD5 only
PASS  score = F65_74 0.310 + DUAL 0.180 + DIAB_CC 0.302 + CKD5 0.815
PASS  PY2025 blend = 0.33 V24 + 0.67 V28
PASS  normalize: 1.05 / 1.05 x (1-0.059) = 0.941
```
