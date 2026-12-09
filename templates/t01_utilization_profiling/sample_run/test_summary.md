# Test summary - t01_utilization_profiling

pytest: **18 passed**, 0 failed, 0 errors, 0 skipped, 0 xfailed (exit 0, 4.2 s)

| test file | passed | failed/error | skipped/xfail | seconds |
|---|---|---|---|---|
| `tests/test_t01_checks_sql.py` | 5 | 0 | 0 | 1.55 |
| `tests/test_t01_methods.py` | 10 | 0 | 0 | 0.12 |
| `utilization_profiling/data.py` | 1 | 0 | 0 | 0.00 |
| `utilization_profiling/methods.py` | 1 | 0 | 0 | 0.00 |
| `utilization_profiling/prep.py` | 1 | 0 | 0 | 0.02 |

selftest (`python run.py --selftest`, exit 0):

```
PASS  transfer (admit 1 day after discharge) merges into one stay
PASS  readmission 12 days after discharge is flagged
PASS  exact Poisson CI for 10 events / 1,200 MM = 48.0-183.9
PASS  describe: mean > median for skewed data
```
