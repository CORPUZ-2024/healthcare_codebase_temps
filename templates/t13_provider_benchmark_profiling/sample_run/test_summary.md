# Test summary - t13_provider_benchmark_profiling

pytest: **17 passed**, 0 failed, 0 errors, 0 skipped, 0 xfailed (exit 0, 6.9 s)

| test file | passed | failed/error | skipped/xfail | seconds |
|---|---|---|---|---|
| `provider_benchmark_profiling/methods.py` | 2 | 0 | 0 | 0.02 |
| `tests/test_t13_benchmarking.py` | 15 | 0 | 0 | 3.76 |

selftest (`python run.py --selftest`, exit 0):

```
PASS  O/E: A = 2/1, B = 1/1
PASS  funnel at E=100: 95% limits ~0.81-1.20
PASS  EB pulls the small provider (O=0, E=2) furthest toward 1
PASS  EB reliability rises with expected count
```
