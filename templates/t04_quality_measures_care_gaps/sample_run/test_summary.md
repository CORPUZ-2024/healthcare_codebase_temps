# Test summary - t04_quality_measures_care_gaps

pytest: **47 passed**, 0 failed, 0 errors, 0 skipped, 0 xfailed (exit 0, 11.9 s)

| test file | passed | failed/error | skipped/xfail | seconds |
|---|---|---|---|---|
| `quality_measures_care_gaps/methods.py` | 8 | 0 | 0 | 0.04 |
| `tests/test_t04_checks_sql.py` | 8 | 0 | 0 | 4.17 |
| `tests/test_t04_engine.py` | 15 | 0 | 0 | 0.24 |
| `tests/test_t04_rates_gaps.py` | 16 | 0 | 0 | 4.80 |

selftest (`python run.py --selftest`, exit 0):

```
PASS  mammogram on first day of the 27-month window counts
PASS  mammogram one day before the window is an open gap
PASS  hospice in MY excludes
PASS  men are not in the BCS population
PASS  45-day gap passes CE, 46-day gap fails
PASS  Wilson 0/10 upper = 0.2775
PASS  Jeffreys 0/10 upper = 0.2172
```
