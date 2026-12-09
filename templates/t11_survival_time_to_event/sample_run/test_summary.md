# Test summary - t11_survival_time_to_event

pytest: **16 passed**, 0 failed, 0 errors, 0 skipped, 0 xfailed (exit 0, 8.2 s)

| test file | passed | failed/error | skipped/xfail | seconds |
|---|---|---|---|---|
| `tests/test_t11_survival.py` | 16 | 0 | 0 | 4.91 |

selftest (`python run.py --selftest`, exit 0):

```
PASS  KM: 1 - S(2) = 0.25
PASS  KM: 1 - S(4) = 0.625
PASS  naive share by day 4 = 2/4 (understates 0.625)
PASS  person-period: A (event day 2) = 1 row, event
PASS  person-period: D (censored day 5) = 3 rows, no event
```
