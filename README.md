# healthcare_codebase_temps

A generalist toolkit of **standalone, tested codebase templates** for staff-level healthcare
analytics — population health and risk, health economics and value-based care, clinical outcomes
and evidence generation, and cross-functional measurement. Each template runs on seeded synthetic
data out of the box, documents a public test dataset, and implements a **standard** method plus an
**alternative** with the trade-off that makes you switch.

> **v1.0:** 16 templates + a 31-entry glossary; 351 template tests + 62 orchestrator tests green, every method choice with a STANDARD and an ALTERNATIVE implementation (latest run: [`orchestrator/run_status/LATEST.md`](orchestrator/run_status/LATEST.md)).
> Find a workflow: [`WORKFLOW_CATALOG.md`](WORKFLOW_CATALOG.md) (39 workflows → template or glossary entry).
> Plan (as built): [`IMPLEMENTATION_PLAN.txt`](IMPLEMENTATION_PLAN.txt). Build notes (every template, bugs found, decisions):
> [`docs/build/BUILD_NOTES.md`](docs/build/BUILD_NOTES.md). Status and handoff: [`docs/build/`](docs/build/).

## Quick start (Windows / VS Code)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
run_all_tests.bat                      # every template's tests -> orchestrator\run_status\LATEST.md
python orchestrator\run_all_tests.py --glossary   # ... plus every glossary copy block
cd templates\t05_tcoc_pmpm_mlr
python run.py                          # demo -> outputs\
python run.py --selftest               # checks without pytest
```

## Templates

| ID | Template | Area | Standard vs. alternative (headline) | Status |
|---|---|---|---|---|
| t00 | [claims_foundation](templates/t00_claims_foundation) | Data foundation | latest-version vs. net-of-deltas; daily vs. mid-month member-months | ✅ |
| t01 | [utilization_profiling](templates/t01_utilization_profiling) | Population health | exact Poisson vs. member-bootstrap CI; readmits per index vs. per 1,000 | ✅ |
| t02 | [hcc_risk_adjustment](templates/t02_hcc_risk_adjustment) | Risk adjustment | published (FAKE) weights vs. re-estimated weights | ✅ |
| t03 | [predictive_risk_stratification](templates/t03_predictive_risk_stratification) | Risk | logistic vs. gradient boosting; capacity tiers vs. k-means | ✅ |
| t04 | [quality_measures_care_gaps](templates/t04_quality_measures_care_gaps) | Quality | Wilson vs. Jeffreys; admin vs. hybrid | ✅ |
| t05 | [tcoc_pmpm_mlr](templates/t05_tcoc_pmpm_mlr) | Health economics | ratio-of-sums vs. mean-of-members PMPM; regulatory vs. simple MLR | ✅ |
| t06 | [roi_cost_offset](templates/t06_roi_cost_offset) | Health economics | matched DiD vs. two-part / bootstrap | ✅ |
| t07 | [vbc_contract_modeling](templates/t07_vbc_contract_modeling) | VBC | deterministic reconciliation vs. Monte Carlo | ✅ |
| t08 | [claims_completion_forecast](templates/t08_claims_completion_forecast) | Actuarial | chain-ladder + SARIMAX vs. Bornhuetter-Ferguson + ETS | ✅ |
| t09 | [study_design_power](templates/t09_study_design_power) | Evidence | analytic vs. simulation power | ✅ |
| t10 | [causal_impact_evaluation](templates/t10_causal_impact_evaluation) | Evidence | DiD + event study / PSM vs. AIPW / ITS (GLSAR) | ✅ |
| t11 | [survival_time_to_event](templates/t11_survival_time_to_event) | Evidence | lifelines KM/Cox vs. statsmodels PHReg / discrete-time hazard | ✅ |
| t12 | [patient_reported_outcomes](templates/t12_patient_reported_outcomes) | Evidence | mixed model (MMRM-style) vs. ANCOVA / GEE | ✅ |
| t13 | [provider_benchmark_profiling](templates/t13_provider_benchmark_profiling) | Performance | O/E + EB shrinkage vs. mixed model | ✅ |
| t14 | [metric_layer_dbt_style](templates/t14_metric_layer_dbt_style) | Cross-functional | SQL models on DuckDB vs. pandas; t-test vs. CUPED | ✅ |
| t15 | [ops_lifecycle_prior_auth](templates/t15_ops_lifecycle_prior_auth) | Operations | KM time-to-start vs. cohort tables; PA metrics + Pareto | ✅ |

Niche workflows that are snippets rather than templates: [`glossary/niche_workflows_glossary.html`](glossary/niche_workflows_glossary.html): 31 entries, each with a copy-paste block that self-tests (`python -m pytest glossary`, or `python orchestrator/run_all_tests.py --glossary`).

## Sample runs: what a run looks like

Committed snapshots of real runs, so you can see the output without installing anything:

| Level | Folder | Contents |
|---|---|---|
| Orchestrator | [`orchestrator/sample_run/`](orchestrator/sample_run/README.md) | `RUN_LOG.txt` (console), `summary.md` / `summary.csv` (demo, selftest and pytest status per template), `all_test_results.csv` (every test of every template), `orchestrator_selftests.txt` |
| Template | `templates/<template>/sample_run/` (e.g. [t05](templates/t05_tcoc_pmpm_mlr/sample_run/README.md)) | `RUN_LOG.txt` (demo + selftest + pytest console), `test_results.csv` (one row per test), `test_summary.md`, `final_tables/` (every table the demo writes, first 50 rows), `MANIFEST.csv` (full row counts and columns) |

Each template is run in its own process with the template folder as the working directory, which is
exactly how it runs when copied out as a standalone codebase. Regenerate with
`python orchestrator/make_sample_runs.py` (all) or `--only t05,t13`. The routine pass/fail board is still
[`orchestrator/run_status/LATEST.md`](orchestrator/run_status/LATEST.md).

## Inputs: what to source from where, and how the test runs treated them

**Nothing is downloaded by the code or the tests.** Every test, demo and sample run uses seeded synthetic data
from each template's `data.py` (seed in `config.py`). Reference tables that are licensed or payer-specific ship as
**FAKE** files with the real layout. The table below says where the real version of each input comes from, which
templates use it, and the exact `.py` location where a value is hard-coded. Line numbers are as of this version; the
constant or function name is the stable pointer.

### Reference data and code sets

| Input | Source (site) | Used by | How the tests treated it | Hard-coded in |
|---|---|---|---|---|
| Claims variable definitions: claim type, Type of Bill, revenue center, place of service, claim status, payment fields; Medicare FFS (RIF) and Medicaid TAF layouts | **ResDAC** — resdac.org → *CMS Data* → file and variable documentation (search the variable, e.g. "type of bill", "revenue center code"); DE-SynPUF codebook on cms.gov | t00, t01, t05 (claims prep), t08 (incurred / paid dates) | Synthetic claims use those code conventions. The service-category rules are fixed in code. | `t00…/claims_foundation/methods.py:231-237` (`_line_category`: TOB `11x` inpatient, `13x` outpatient, revenue `045x` ED, POS `12` home, POS `02`/`10` telehealth, HCBS HCPCS); same rules copied in `t01…/utilization_profiling/prep.py:143-149` and `t05…/tcoc_pmpm_mlr/prep.py:143-149`; `SERVICE_CATEGORY_ORDER` `t00…/methods.py:220` |
| Revenue codes and Type of Bill values | **NUBC** UB-04 manual (licensed, nubc.org); value lists are documented per variable on **ResDAC** | t00, t01, t05 | Only the prefixes above are used. | as above |
| Place of service codes | **CMS** Place of Service code set (cms.gov → Medicare → Coding & billing → Place of service codes) | t00, t01, t05 | `02`, `10`, `12` only | `t00…/methods.py:236-237` (+ copies in `prep.py`) |
| ICD-10-CM (diagnoses), ICD-10-PCS (procedures) | **CMS** ICD-10 code files (cms.gov → Medicare → Coding & billing → ICD-10, updated every Oct 1); also CDC NCHS | t00–t05, t02 (mapping), t04 (value sets) | Generators draw from a short hand-picked list. Checks test the code **format** only, not whether a code exists in the release. | `ICD10_DX`: `t00…/data.py:29`, `t01…/data.py:31`, `t05…/data.py:32`; `ICD10_CM_RE`: `t00…/checks.py:14`; `CONDITIONS` (condition → ICD-10 codes): `t02…/data.py:27`; diabetes and exclusion codes in `t04…/data.py:134,149`; PCS `0HTV0ZZ` in `t04…/reference/FAKE_value_sets.csv` |
| HCPCS Level II and CPT | **CMS** HCPCS quarterly files (cms.gov → Medicare → Coding & billing → HCPCS); **CPT is AMA-licensed** (not redistributable) | t00, t01, t04, t05 | Short hand-picked list with typical allowed amounts. Format check only. | `PROF_CODES`: `t00…/data.py:39`, `t01…/data.py:41`, `t05…/data.py:42`; ED E&M `99281-99285` and HCBS `T1019/S5125/S5130/T1020` in `_line_category` (above); `HCPCS_RE`: `t00…/checks.py:15`; CPT/HCPCS in `t04…/data.py:130,151,153` |
| NDC (drugs) and drug classes | **FDA** NDC Directory (fda.gov → National Drug Code Directory); **NLM RxNorm** for ingredient and class groupers | t00 (`normalize_ndc11`), t02 (drug evidence) | Synthetic NDCs are random 11-digit strings. Drug classes are labels, not mapped from NDCs. | random NDC `t00…/data.py:220`; `DRUG_CLASSES` `t00…/data.py:47`; `RX_FOR` `t02…/data.py:40`; drug-class → HCC suspect map `t02…/hcc_risk_adjustment/methods.py:232` |
| NPI | **CMS NPPES** NPI files (download.cms.gov/nppes) | t00 | Synthetic NPIs are built with the Luhn rule. The rule (prefix `80840`) is a standard, not data. | `t00…/checks.py:44`, `t00…/data.py:58` |
| Risk-adjustment model: ICD-10 → HCC mapping, hierarchies, coefficients, normalization factor, coding-pattern adjustment | **CMS** Risk Adjustment page (cms.gov → Medicare → Payment → Medicare Advantage rates & statistics → Risk adjustment) + the annual **Rate Announcement**; Medicaid: **CDPS+Rx** (hwstudy.ucsd.edu/cdps) or the state model; ACA: HHS-HCC (CCIIO) | t02 | **FAKE** tables in `t02…/reference/FAKE_*.csv`. The normalization factor is illustrative. | `ACCEPTABLE_SOURCES` `t02…/methods.py:14`; `INTERACTIONS` `:15`; `BLEND_WEIGHTS` `:17` (the real V24/V28 phase-in percentages); `normalization_factor` (illustrative) `t02…/config.py:12`; `coding_intensity` 5.9% (statutory minimum) `config.py:13` |
| Chronic-condition flags (CHF, COPD, diabetes …) | **CCW** chronic condition algorithms (ccwdata.org → condition categories), or your own value sets | t03 features (would replace the synthetic flags) | Flags are generated directly; no algorithm runs. | `FEATURES` `t03…/data.py:28` |
| Quality measure specifications and value sets | **NCQA** HEDIS specs and Value Set Directory (licensed; the Core Set subset is free after registration); **CMS** Medicaid & CHIP Core Set technical specifications (medicaid.gov); **VSAC** for eCQM value sets (vsac.nlm.nih.gov, free UMLS account) | t04 | **FAKE** YAML specs (`t04…/measures/FAKE_*.yaml`) shaped like HEDIS, and **FAKE** value sets (`t04…/reference/FAKE_value_sets.csv`) | small-denominator rule `min_denominator=30` `t04…/config.py:19`; NCQA hybrid sample `411` `config.py:20` |
| State quality benchmarks | **data.medicaid.gov**, Child and Adult Core Set state rates | t04 | Built in memory by `generate_fake_core_set` with the public headers, then read by the real loader | `CORE_SET_COLS` `t04…/data.py:168`; `generate_fake_core_set` `data.py:205` |
| Medicare cost benchmarks | **data.cms.gov**, Medicare Geographic Variation (national / state / county) | t05 | Loader only. **No test covers it.** | `load_geovar_puf` `t05…/data.py:315`; FAKE premiums `PREMIUM_PMPM` `t05…/data.py:298`; MLR minimum 85% `t05…/config.py:14` |
| Cost distributions and PRO items (SF-12/VR-12, PHQ-2, K6) | **AHRQ MEPS** Household Component full-year files (meps.ahrq.gov) | t06, t12 | Tests write a tiny CSV with MEPS headers to `tmp_path` and run the real loader | `load_meps_totexp` `t06…/data.py:112`; `MEPS_PRO_COLS` `t12…/data.py:101` |
| ACO results | **data.cms.gov**, Shared Savings Program ACO performance-year PUF; rules in 42 CFR 425 | t07 | Tests use a tiny PUF-shaped CSV. Contract terms are **FAKE** YAML (`t07…/contracts/`). | `MSSP_PUF_COLS` `t07…/data.py:112`; required contract fields `REQUIRED` `t07…/checks.py:8` |
| Hospital readmission benchmarks | **CMS Provider Data Catalog** (data.cms.gov/provider-data), Hospital Readmissions Reduction Program; optional Medicare Physician & Other Practitioners PUF for volumes | t13 | `generate_fake_hrrp` writes a FAKE national file with the public headers | `HRRP_COLS` `t13…/data.py:48`; `generate_fake_hrrp` `data.py:79` |
| Patient-reported outcome instruments | **PHQ-9**: public domain (phqscreeners.com); licensed scales (e.g. Zarit Burden Interview) from the rights holder | t12 | PHQ-9 scoring rules are real (item ids only, no wording). The caregiver-burden scale is **FAKE**. | `t12…/instruments/PHQ9.yaml`, `FAKE_CAREGIVER_BURDEN.yaml` |
| Prior-authorization timeframes and public metrics | **CMS-0057-F** (Interoperability and Prior Authorization final rule: cms.gov fact sheet, Federal Register text); metrics are posted **payer by payer** (no single download) | t15 | Targets as published (72 h expedited, 7 days standard). Denial reasons are **FAKE**. | `expedited_target_hours` / `standard_target_hours` `t15…/config.py:12-13`; `DENIAL_REASONS` `t15…/data.py:24` |
| Claims test file (structure and volume) | **CMS DE-SynPUF** 2008–2010 (cms.gov → Medicare claims synthetic public use files) | t00, t01, t02, t03, t05, t08, t11 | Optional: `run.py --synpuf …`. **No test reads SynPUF.** Its ICD-9 codes intentionally fail the ICD-10 checks. | `SYNPUF_CARRIER_MAP` `t00…/data.py:261`, `t01…/data.py:263`, `t05…/data.py:264`; `SYNPUF_IP_MAP` `t01…/data.py:294` |

### How the test runs treated inputs

* **Synthetic with a known truth.** Generators plant the effect, the trap or the defect each method is
  meant to handle (e.g. a 20% program effect in t06, non-proportional hazards in t11, open referrals at the
  data cut in t15). Tests score each STANDARD and ALTERNATIVE method against that truth.
* **FAKE reference files** (`FAKE_` prefix: t02 HCC tables, t04 measure specs and value sets, t07
  contracts, t12 burden scale) keep the real layout, so you can drop in the licensed or official file by
  copying its columns. Do not use them for payment, reporting or anything outside teaching.
* **Public-file loaders** are tested on tiny files with the real column headers that the tests write
  themselves (Core Set, MEPS, MSSP PUF, HRRP, claim lines). The SynPUF and Geographic Variation loaders run
  only from `run.py` and have no test.
* **Real-world constants in code** (verify them every year): CMS-HCC blend weights, the 5.9% coding-pattern
  adjustment, the 85% MLR minimum, CMS-0057-F decision timeframes, the NCQA hybrid sample of 411, the
  denominator-of-30 rule, the 45-day continuous-enrollment gap, the NPI Luhn prefix, the NDC 5-4-2 layout and
  the service-category code rules. Everything else in `config.py` is a demo setting.
* Downloaded files go in each template's `data/` folder, which is gitignored. Each `data/README.md` lists the
  file, URL, licence and column mapping.

## Rules that keep it modular

* Templates never import each other or the orchestrator; shared helpers are **copied**.
* The orchestrator (`orchestrator/`) discovers templates by folder name and runs each in its own
  process; it imports only the standard library. Its tests enforce both rules.
* Only generated data is committed. Public files go in each template's `data/` (gitignored).

See [`docs/CONVENTIONS.md`](docs/CONVENTIONS.md), [`docs/DEBUG_WITHOUT_AI.md`](docs/DEBUG_WITHOUT_AI.md),
[`docs/ADDING_A_TEMPLATE.md`](docs/ADDING_A_TEMPLATE.md).
