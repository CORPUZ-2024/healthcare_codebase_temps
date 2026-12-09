# Test summary - t06_roi_cost_offset

pytest: **26 passed**, 0 failed, 0 errors, 0 skipped, 0 xfailed (exit 0, 6.6 s)

| test file | passed | failed/error | skipped/xfail | seconds |
|---|---|---|---|---|
| `roi_cost_offset/methods.py` | 1 | 0 | 0 | 0.01 |
| `tests/test_t06_data_checks_sql.py` | 11 | 0 | 0 | 0.49 |
| `tests/test_t06_methods.py` | 14 | 0 | 0 | 2.59 |

selftest (`python run.py --selftest`, exit 0):

```
PASS  ROI: 72,000 gross - 45,000 cost = 27,000 net, ROI 0.60
PASS  break-even = fee 25 + 150/12 = 37.50 PMPM
PASS  DiD = (75-150) - (90-75) = -90 PMPM
PASS  naive pre/post = -75 PMPM (overstates savings)
PASS  tornado: savings bar is widest
```
