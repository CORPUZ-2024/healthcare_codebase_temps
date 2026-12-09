# Test summary - t12_patient_reported_outcomes

pytest: **15 passed**, 0 failed, 0 errors, 0 skipped, 0 xfailed (exit 0, 9.5 s)

| test file | passed | failed/error | skipped/xfail | seconds |
|---|---|---|---|---|
| `patient_reported_outcomes/methods.py` | 2 | 0 | 0 | 0.01 |
| `tests/test_t12_pro.py` | 13 | 0 | 0 | 6.39 |

selftest (`python run.py --selftest`, exit 0):

```
PASS  PHQ-9 all 2s = 18
PASS  PHQ-9 one item missing -> prorated 18
PASS  PHQ-9 two items missing -> unscorable
PASS  burden all 0 answered: 3 reverse items count 4 each = 12
PASS  PHQ-9 18 = 'moderately severe'
```
