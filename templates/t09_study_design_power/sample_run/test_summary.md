# Test summary - t09_study_design_power

pytest: **23 passed**, 0 failed, 0 errors, 0 skipped, 0 xfailed (exit 0, 4.2 s)

| test file | passed | failed/error | skipped/xfail | seconds |
|---|---|---|---|---|
| `study_design_power/methods.py` | 3 | 0 | 0 | 0.02 |
| `tests/test_t09_power.py` | 12 | 0 | 0 | 1.48 |
| `tests/test_t09_randomization_sap_checks.py` | 8 | 0 | 0 | 0.56 |

selftest (`python run.py --selftest`, exit 0):

```
PASS  n per arm 20% vs 15% = 903 (Cohen's h)
PASS  n per arm d = 0.5 = 64
PASS  DEFF(40, 0.02) = 1.78
PASS  MDE at the planned n returns the planned p2
PASS  power at the solved n >= 80%
```
