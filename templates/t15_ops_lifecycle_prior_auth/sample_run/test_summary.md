# Test summary - t15_ops_lifecycle_prior_auth

pytest: **12 passed**, 0 failed, 0 errors, 0 skipped, 0 xfailed (exit 0, 1.4 s)

| test file | passed | failed/error | skipped/xfail | seconds |
|---|---|---|---|---|
| `ops_lifecycle_prior_auth/methods.py` | 1 | 0 | 0 | 0.03 |
| `tests/test_t15_ops.py` | 11 | 0 | 0 | 0.24 |

selftest (`python run.py --selftest`, exit 0):

```
PASS  KM: S(2) = 0.75, S(4) = 0.375
PASS  expedited: 48h within 72h, 96h not -> 50%
PASS  standard: 120h within 168h, 193h not -> 50%
PASS  expedited overturn rate = 1/1
```
