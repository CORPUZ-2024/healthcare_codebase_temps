# Test summary - t05_tcoc_pmpm_mlr

pytest: **21 passed**, 0 failed, 0 errors, 0 skipped, 0 xfailed (exit 0, 2.3 s)

| test file | passed | failed/error | skipped/xfail | seconds |
|---|---|---|---|---|
| `tcoc_pmpm_mlr/data.py` | 1 | 0 | 0 | 0.03 |
| `tcoc_pmpm_mlr/prep.py` | 1 | 0 | 0 | 0.02 |
| `tests/test_t05_checks_sql.py` | 5 | 0 | 0 | 1.01 |
| `tests/test_t05_methods.py` | 14 | 0 | 0 | 0.09 |

selftest (`python run.py --selftest`, exit 0):

```
PASS  PMPM ratio of sums = 450 / 1.5 = 300
PASS  additive decomposition adds up
PASS  log trend: 1.10 x 1.05 - 1 = 15.5%
PASS  MLR 0.80 -> remittance 5% of net premium
PASS  percentile cap never raises cost
PASS  fee as admin lowers MLR more than fee as claims
```
