# Test summary - t14_metric_layer_dbt_style

pytest: **19 passed**, 0 failed, 0 errors, 0 skipped, 0 xfailed (exit 0, 5.6 s)

| test file | passed | failed/error | skipped/xfail | seconds |
|---|---|---|---|---|
| `metric_layer_dbt_style/dbt_lite.py` | 1 | 0 | 0 | 0.00 |
| `metric_layer_dbt_style/methods.py` | 2 | 0 | 0 | 0.02 |
| `tests/test_t14_metric_layer.py` | 16 | 0 | 0 | 3.49 |

selftest (`python run.py --selftest`, exit 0):

```
PASS  build order a -> b -> c
PASS  ref() compiles to the relation name
PASS  unique test finds the duplicated id
PASS  not_null test finds the NULL
PASS  SRM flags 5,000 vs 4,700
```
