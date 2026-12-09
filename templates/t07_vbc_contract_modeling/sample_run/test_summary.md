# Test summary - t07_vbc_contract_modeling

pytest: **34 passed**, 0 failed, 0 errors, 0 skipped, 0 xfailed (exit 0, 4.6 s)

| test file | passed | failed/error | skipped/xfail | seconds |
|---|---|---|---|---|
| `tests/test_t07_checks_puf.py` | 7 | 0 | 0 | 0.05 |
| `tests/test_t07_settlement.py` | 24 | 0 | 0 | 2.06 |
| `vbc_contract_modeling/methods.py` | 3 | 0 | 0 | 0.01 |

selftest (`python run.py --selftest`, exit 0):

```
PASS  ENHANCED 5% savings, q 0.9: ACO gets 0.75 x 0.9 x $500K = $337,500
PASS  ENHANCED 5% loss: loss rate 1 - 0.675 = 0.325 floored to 0.40 -> owes $200,000
PASS  BASIC one-sided: a 5% loss costs the ACO nothing
PASS  1% savings is inside the 2% corridor
PASS  every reconciliation closes
```
