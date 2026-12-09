# Test summary - t00_claims_foundation

pytest: **30 passed**, 0 failed, 0 errors, 0 skipped, 0 xfailed (exit 0, 2.7 s)

| test file | passed | failed/error | skipped/xfail | seconds |
|---|---|---|---|---|
| `claims_foundation/data.py` | 1 | 0 | 0 | 0.03 |
| `claims_foundation/methods.py` | 2 | 0 | 0 | 0.02 |
| `tests/test_t00_checks.py` | 7 | 0 | 0 | 0.35 |
| `tests/test_t00_methods.py` | 17 | 0 | 0 | 0.50 |
| `tests/test_t00_sql_twin.py` | 3 | 0 | 0 | 0.54 |

selftest (`python run.py --selftest`, exit 0):

```
PASS  NPI Luhn example 1234567893
PASS  latest-version output is unique on claim_id+line_seq
PASS  replacement(latest) == delta(net) paid total
PASS  15/31 proration = 0.484
PASS  no member has > 1.0 member-month in a month
PASS  NDC 4-4-2 -> 11 digits
PASS  every claim gets exactly one category
```
