# Statistical Analysis Plan — Transitional care for high-risk discharges (FAKE)

**Version:** 0.1  ·  **Date:** 2026-12-08  ·  **Author:** Analytics
**Status:** DRAFT — to be finalized and signed before any outcome data are unblinded.

## 1. Objective
Estimate the effect of a 30-day transitional-care program on 30-day all-cause readmission.

## 2. Design
* **Type:** Pragmatic, cluster-randomized (primary-care practice), parallel, 1:1
* **Unit of randomization:** practice
* **Stratification:** region x practice size (permuted blocks of random size 2 and 4)
* **Arms:** usual care; transitional care
* **Follow-up:** 30 days post-discharge (primary); 6 months (cost)

## 3. Endpoints
| Role | Endpoint | Definition | Summary measure |
|---|---|---|---|
| Primary | 30-day readmission | any inpatient admission 1-30 days after index discharge (t01 definition) | risk difference |
| Secondary | caregiver burden | FAKE 0-88 burden score at 30 days | mean difference |
| Exploratory | 6-month PMPM | paid claims PMPM, 6 months (t05/t06) | DiD in PMPM |

## 4. Sample size justification
To detect a reduction from 18% to 14% (two-sided alpha 0.05, power 80%) an individually randomized trial needs 1,314 per arm. Randomizing practices of ~40 patients with ICC 0.02 inflates this by the design effect; simulation (cluster-level t test) gives 79% power at the planned size.

| Quantity | Value |
|---|---|
| Two-sided alpha | 0.05 |
| Power | 80% |
| Assumed control rate | 18% |
| Minimum clinically important rate (treatment) | 14% |
| n per arm (individual randomization) | 1,314 |
| Design effect (cluster size 40, ICC 0.02) | 1.78 |
| Clusters per arm / patients per arm | 59 / 2,360 |
| Inflated for 10% attrition | 2,623 per arm |

## 5. Analysis methods
* **Primary:** GEE logistic regression (exchangeable, practice clusters) with robust SE; sensitivity: cluster-level t test
* **Secondary:** linear mixed model (practice random intercept), baseline-adjusted (t12)
* **Covariates (pre-specified):** stratification factors, baseline risk score
* **Estimand:** intention-to-treat difference in 30-day readmission risk

## 6. Missing data
Primary endpoint from claims (complete for enrolled members). Burden: multiple imputation under MAR; tipping-point sensitivity.

## 7. Multiplicity
One primary endpoint at alpha 0.05; secondary endpoints tested hierarchically.

## 8. Subgroups (pre-specified, interpreted as exploratory)
age 65+, prior-year admissions >= 2, caregiver present

## 9. Interim analyses and stopping
None planned.

## 10. Deviations
Any change to this plan after unblinding is reported as a deviation with its rationale.
