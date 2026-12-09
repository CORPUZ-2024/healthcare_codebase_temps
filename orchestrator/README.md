# Orchestrator

Runs every template's test suite and writes a status report. It is an **observer**:

* discovers templates by folder convention (`templates/tNN_*/tests/`); `_skeleton` is ignored
* runs each template in its **own subprocess** with the template folder as working directory
* reads results only from the exit code and a JUnit XML file
* imports only the Python standard library — never template code

Delete the orchestrator and every template still runs. Delete a template and the
orchestrator simply finds one fewer.

## Usage

```bash
python orchestrator/run_all_tests.py                  # everything
python orchestrator/run_all_tests.py --list           # what was found
python orchestrator/run_all_tests.py --only t03,t05   # by id
python orchestrator/run_all_tests.py --group D        # by workflow type (A-G)
python orchestrator/run_all_tests.py --intent EXPLAIN # by intent
python orchestrator/run_all_tests.py --selftest       # no pytest? uses run.py --selftest
python orchestrator/run_all_tests.py --jobs 4         # parallel
python orchestrator/run_all_tests.py -k known_answer  # pass a -k filter to every suite
python orchestrator/run_all_tests.py --glossary      # also run every glossary copy block (opt-in, ~30 s)
```

Windows shortcut: `run_all_tests.bat` (uses `.venv` if present).

## Output — `orchestrator/run_status/`

| File | Content |
|---|---|
| `LATEST.md`, `latest.json`, `latest.html` | status of the most recent run (overwritten, committed) |
| `history/<timestamp>/summary.*` | every run's summary (gitignored) |
| `history/<timestamp>/logs/<template>.log` | full stdout/stderr per template |
| `history/<timestamp>/logs/<template>.junit.xml` | per-test results |
| `run_log.csv` | one appended row per template per run (gitignored) |

Status values: `PASS`, `FAIL` (a test failed), `ERROR` (collection/import error or crash),
`TIMEOUT`, `NO_TESTS`. Exit code is 0 only when every template is `PASS`.

## Sample runs — `make_sample_runs.py`

```bash
python orchestrator/make_sample_runs.py               # every template
python orchestrator/make_sample_runs.py --only t05    # one template
```

Runs each template's demo (`run.py`), selftest and pytest in its own process (cwd = the template, as
if it were a standalone repo) and writes committed snapshots:

| Folder | Content |
|---|---|
| `orchestrator/sample_run/` | `RUN_LOG.txt`, `summary.md` / `.csv`, `all_test_results.csv`, `orchestrator_selftests.txt` |
| `templates/<t>/sample_run/` | `RUN_LOG.txt`, `test_results.csv`, `test_summary.md`, `final_tables/` (demo outputs, CSVs cut to 50 rows), `MANIFEST.csv` |

Machine-specific paths are replaced by `<repo>` / `<template>`. Same contract as `run_all_tests.py`:
stdlib only, template code never imported.

## Its own tests

`python -m pytest orchestrator` — discovery, runner, report, CLI exit codes, the
**independence contract** (no template references the orchestrator or another template;
the orchestrator is stdlib-only; every template has the required files), and the
**method contract** (`test_orch_method_contract.py`): every row of every template's "Method choices"
table names a STANDARD and an ALTERNATIVE function that exist in the template's package, and every one
of those functions is called in the template's tests.
