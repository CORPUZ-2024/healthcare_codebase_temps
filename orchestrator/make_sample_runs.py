"""
make_sample_runs.py - capture a COMMITTED example of what every template produces when run.

    python orchestrator/make_sample_runs.py                 # every template + orchestrator summary
    python orchestrator/make_sample_runs.py --only t05,t13  # a subset (orchestrator summary covers the subset)
    python orchestrator/make_sample_runs.py --max-rows 50   # rows kept per final table (default 50)

For each template (in its own subprocess, cwd = the template folder, exactly as if it were a
standalone repo) it runs:

    1. python run.py              -> the demo: console log + the final tables in outputs/
    2. python run.py --selftest   -> plain-assert checks (no pytest)
    3. python -m pytest           -> the template's own test suite (JUnit XML parsed to a table)

and writes ``templates/<template>/sample_run/``:

    RUN_LOG.txt          console output of steps 1-3 with commands, exit codes and timings
    test_results.csv     one row per test: file, test, outcome, seconds, message
    test_summary.md      counts by test file + the selftest lines
    final_tables/        every file the demo wrote to outputs/ (CSV truncated to --max-rows rows;
                         PNG / SQL / Markdown copied as-is)
    MANIFEST.csv         each final table: full row and column count, rows kept, columns
    README.md            what each file is and the commands to regenerate it standalone

and ``orchestrator/sample_run/``:

    RUN_LOG.txt          this program's console output
    summary.md / .csv    one row per template: demo / selftest / pytest status, counts, seconds
    all_test_results.csv every template's test rows in one table
    orchestrator_selftests.txt   output of `python -m pytest orchestrator`
    README.md

Paths are written relative to the repo (``<repo>/...``) so no machine-specific path is committed.
Same independence contract as run_all_tests.py: standard library only, template code never imported.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import platform
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

from discover import TemplateInfo, apply_filters, discover  # noqa: E402

TABLE_EXT = {".csv"}
COPY_EXT = {".png", ".svg", ".sql", ".md", ".txt", ".json", ".html"}


def _clean(text: str, tdir: Path | None = None) -> str:
    """Replace machine-specific absolute paths with <repo>-relative ones."""
    out = text or ""
    for root, label in ((tdir, "<template>"), (REPO, "<repo>")):
        if root is None:
            continue
        for form in {str(root), str(root).replace("\\", "/"), str(root).replace("/", "\\")}:
            out = out.replace(form, label)
    out = out.replace(sys.executable, "python")
    return out


def _run(cmd: list[str], cwd: Path, timeout: int) -> dict:
    """Run one command; return exit code, seconds, stdout, stderr (never raises on failure)."""
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace")
        code, so, se = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        code, so, se = "TIMEOUT", (e.stdout or "") if isinstance(e.stdout, str) else "", f"timed out after {timeout}s"
    return {"cmd": cmd, "exit": code, "seconds": round(time.perf_counter() - t0, 1), "stdout": so, "stderr": se}


def junit_rows(xml_path: Path) -> list[dict]:
    """One dict per <testcase>: file, test, outcome (passed/failed/error/skipped/xfailed), seconds, message."""
    if not xml_path.exists():
        return []
    rows = []
    for case in ET.parse(xml_path).getroot().iter("testcase"):
        outcome, msg = "passed", ""
        for tag in ("failure", "error", "skipped"):
            el = case.find(tag)
            if el is not None:
                outcome = {"failure": "failed", "error": "error", "skipped": "skipped"}[tag]
                msg = (el.get("message") or "").strip().splitlines()[0][:200] if el.get("message") else ""
                if tag == "skipped" and "xfail" in (el.get("type", "") + msg):
                    outcome = "xfailed"
        cls = case.get("classname", "")
        rows.append({"file": cls.replace(".", "/") + ".py" if cls else "", "test": case.get("name", ""),
                     "outcome": outcome, "seconds": round(float(case.get("time", 0) or 0), 3), "message": msg})
    return rows


def _csv_shape_and_head(src: Path, max_rows: int) -> tuple[int, list[str], list[list[str]]]:
    with src.open(newline="", encoding="utf-8", errors="replace") as f:
        r = csv.reader(f)
        header = next(r, [])
        head, n = [], 0
        for row in r:
            if n < max_rows:
                head.append(row)
            n += 1
    return n, header, head


def capture_tables(outputs: Path, dest: Path, max_rows: int, tdir: Path) -> list[dict]:
    """Copy the demo's outputs/ into final_tables/ (CSV truncated) and return the manifest rows."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    manifest = []
    for src in sorted(p for p in outputs.rglob("*") if p.is_file() and p.name != ".gitkeep"):
        rel = src.relative_to(outputs)
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix.lower() in TABLE_EXT:
            n, header, head = _csv_shape_and_head(src, max_rows)
            with target.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f, lineterminator="\n")
                w.writerow(header)
                w.writerows([[_clean(c, tdir) for c in row] for row in head])
            manifest.append({"file": str(rel).replace("\\", "/"), "rows_full": n, "rows_kept": min(n, max_rows),
                             "n_columns": len(header), "columns": " ".join(header)})
        elif src.suffix.lower() in COPY_EXT:
            if src.suffix.lower() in {".md", ".txt", ".sql", ".json", ".html"}:
                target.write_text(_clean(src.read_text(encoding="utf-8", errors="replace"), tdir), encoding="utf-8")
            else:
                shutil.copy2(src, target)
            manifest.append({"file": str(rel).replace("\\", "/"), "rows_full": "", "rows_kept": "", "n_columns": "",
                             "columns": f"({src.suffix.lstrip('.')} copied as-is)"})
    return manifest


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _block(title: str, r: dict, tdir: Path) -> str:
    cmd = _clean(" ".join(["python"] + r["cmd"][1:]), tdir)
    return (f"\n{'=' * 100}\n{title}\n$ {cmd}\n(cwd = {tdir.name}/)  exit code: {r['exit']}  time: {r['seconds']} s\n{'=' * 100}\n"
            f"{_clean(r['stdout'], tdir).rstrip()}\n"
            + (f"\n--- stderr ---\n{_clean(r['stderr'], tdir).rstrip()}\n" if r["stderr"].strip() else ""))


def sample_run_one(t: TemplateInfo, python: str, max_rows: int, timeout: int) -> dict:
    """Run demo, selftest and pytest for one template and write its sample_run/ folder."""
    tdir = t.path
    out = tdir / "sample_run"
    out.mkdir(exist_ok=True)
    junit = out / "_junit.xml"
    started = dt.datetime.now().isoformat(timespec="seconds")

    demo = _run([python, "run.py"], tdir, timeout) if t.has_run_py else None
    selftest = _run([python, "run.py", "--selftest"], tdir, timeout) if t.has_run_py else None
    pytest_r = _run([python, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={junit}"], tdir, timeout)

    tests = junit_rows(junit)
    if junit.exists():
        junit.unlink()
    _write_csv(out / "test_results.csv", tests, ["file", "test", "outcome", "seconds", "message"])

    manifest = capture_tables(tdir / "outputs", out / "final_tables", max_rows, tdir)
    _write_csv(out / "MANIFEST.csv", manifest, ["file", "rows_full", "rows_kept", "n_columns", "columns"])

    log = [f"SAMPLE RUN - {t.name}\nstarted {started}  |  python {platform.python_version()}  |  {platform.system()} "
           f"{platform.release()}\nRegenerate: python orchestrator/make_sample_runs.py --only {t.tid}  (or the commands "
           f"in sample_run/README.md from inside this folder)\n"]
    if demo:
        log.append(_block("1. DEMO  (writes outputs/ -> copied to sample_run/final_tables/)", demo, tdir))
    if selftest:
        log.append(_block("2. SELFTEST  (plain asserts, no pytest)", selftest, tdir))
    log.append(_block("3. PYTEST  (per-test rows in sample_run/test_results.csv)", pytest_r, tdir))
    (out / "RUN_LOG.txt").write_text("".join(log), encoding="utf-8")

    counts = {k: sum(r["outcome"] == k for r in tests) for k in ("passed", "failed", "error", "skipped", "xfailed")}
    st_lines = [ln for ln in (selftest["stdout"] if selftest else "").splitlines() if ln.startswith(("PASS", "FAIL"))]
    by_file: dict[str, dict] = {}
    for r in tests:
        d = by_file.setdefault(r["file"], {"passed": 0, "failed": 0, "other": 0, "seconds": 0.0})
        d["passed" if r["outcome"] == "passed" else "failed" if r["outcome"] in ("failed", "error") else "other"] += 1
        d["seconds"] += r["seconds"]
    md = [f"# Test summary - {t.name}\n", f"pytest: **{counts['passed']} passed**, {counts['failed']} failed, "
          f"{counts['error']} errors, {counts['skipped']} skipped, {counts['xfailed']} xfailed "
          f"(exit {pytest_r['exit']}, {pytest_r['seconds']} s)\n", "| test file | passed | failed/error | skipped/xfail | seconds |",
          "|---|---|---|---|---|"]
    md += [f"| `{f}` | {d['passed']} | {d['failed']} | {d['other']} | {d['seconds']:.2f} |" for f, d in sorted(by_file.items())]
    md += ["", f"selftest (`python run.py --selftest`, exit {selftest['exit'] if selftest else 'n/a'}):", "", "```"]
    md += st_lines or ["(no run.py)"]
    md += ["```", ""]
    (out / "test_summary.md").write_text("\n".join(md), encoding="utf-8")

    _write_readme(t, out, manifest, max_rows)
    return {"template": t.name, "demo_exit": demo["exit"] if demo else "n/a", "demo_seconds": demo["seconds"] if demo else 0,
            "selftest_exit": selftest["exit"] if selftest else "n/a",
            "selftest_pass": sum(ln.startswith("PASS") for ln in st_lines),
            "selftest_fail": sum(ln.startswith("FAIL") for ln in st_lines),
            "pytest_exit": pytest_r["exit"], **counts, "pytest_seconds": pytest_r["seconds"],
            "final_tables": sum(1 for m in manifest if m["rows_full"] != ""),
            "other_outputs": sum(1 for m in manifest if m["rows_full"] == ""),
            "_tests": [{"template": t.name, **r} for r in tests]}


def _write_readme(t: TemplateInfo, out: Path, manifest: list[dict], max_rows: int) -> None:
    lines = [f"# Sample run - {t.name}", "",
             "A committed snapshot of what this template produces when it is run **on its own** (copied out of this repo,",
             "with only its `requirements.txt` installed). Generated by `python orchestrator/make_sample_runs.py`; every",
             "number comes from the seeded synthetic data, so a re-run reproduces it (apart from timings and dates).", "",
             "| File | What it is |", "|---|---|",
             "| `RUN_LOG.txt` | console output of the demo, the selftest and pytest, with commands, exit codes and timings |",
             "| `test_results.csv` | one row per pytest test: file, test, outcome, seconds, failure message |",
             "| `test_summary.md` | test counts by file, plus the selftest PASS/FAIL lines |",
             f"| `final_tables/` | everything the demo wrote to `outputs/`; CSVs truncated to the first {max_rows} rows |",
             "| `MANIFEST.csv` | each final table's full row count, rows kept here, and columns |", "",
             "## Regenerate standalone (from this template folder)", "", "```bash",
             "pip install -r requirements.txt pytest",
             "python run.py                       > sample_run/RUN_LOG.txt   # demo -> outputs/",
             "python run.py --selftest           >> sample_run/RUN_LOG.txt",
             "python -m pytest -q --junitxml=sample_run/junit.xml          # per-test results",
             "```", "",
             "Inside this repo, `python orchestrator/make_sample_runs.py --only " + t.tid + "` does all of that and",
             "writes the tables below.", "", "## Final tables", "",
             "| File | Rows (full run) | Rows kept | Columns |", "|---|---|---|---|"]
    lines += [f"| `final_tables/{m['file']}` | {m['rows_full']} | {m['rows_kept']} | {m['columns'][:160]} |" for m in manifest]
    lines.append("")
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--templates-root", default=str(REPO / "templates"))
    ap.add_argument("--out", default=str(HERE / "sample_run"), help="orchestrator-level sample_run folder")
    ap.add_argument("--only", help="comma-separated template ids, e.g. t00,t05")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--max-rows", type=int, default=50)
    ap.add_argument("--timeout", type=int, default=900, help="seconds per command")
    ap.add_argument("--skip-orchestrator-tests", action="store_true")
    a = ap.parse_args(argv)

    templates = apply_filters(discover(Path(a.templates_root)), a.only)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    console: list[str] = []

    def say(msg: str) -> None:
        print(msg, flush=True)
        console.append(msg)

    t_start = time.perf_counter()
    say(f"make_sample_runs.py  {dt.datetime.now().isoformat(timespec='seconds')}  python {platform.python_version()}  "
        f"{platform.system()} {platform.release()}")
    say(f"{len(templates)} template(s); final tables truncated to {a.max_rows} rows\n")
    results, all_tests = [], []
    for t in templates:
        say(f"-> {t.name}: demo, selftest, pytest ...")
        r = sample_run_one(t, a.python, a.max_rows, a.timeout)
        all_tests += r.pop("_tests")
        results.append(r)
        ok = r["demo_exit"] in (0, "n/a") and r["selftest_exit"] in (0, "n/a") and r["pytest_exit"] == 0
        say(f"   {'OK  ' if ok else 'FAIL'} demo exit {r['demo_exit']} ({r['demo_seconds']} s) | selftest "
            f"{r['selftest_pass']} PASS / {r['selftest_fail']} FAIL | pytest {r['passed']} passed, {r['failed']} failed, "
            f"{r['error']} errors ({r['pytest_seconds']} s) | {r['final_tables']} tables -> "
            f"templates/{t.name}/sample_run/")

    fields = ["template", "demo_exit", "demo_seconds", "selftest_exit", "selftest_pass", "selftest_fail", "pytest_exit",
              "passed", "failed", "error", "skipped", "xfailed", "pytest_seconds", "final_tables", "other_outputs"]
    _write_csv(out / "summary.csv", results, fields)
    _write_csv(out / "all_test_results.csv", all_tests, ["template", "file", "test", "outcome", "seconds", "message"])

    orch = None
    if not a.skip_orchestrator_tests:
        say("\n-> orchestrator self-tests: python -m pytest orchestrator ...")
        orch = _run([a.python, "-m", "pytest", "orchestrator", "-q", "-p", "no:cacheprovider"], REPO, a.timeout)
        (out / "orchestrator_selftests.txt").write_text(
            f"$ python -m pytest orchestrator -q\nexit code {orch['exit']}  ({orch['seconds']} s)\n\n"
            + _clean(orch["stdout"]) + (("\n--- stderr ---\n" + _clean(orch["stderr"])) if orch["stderr"].strip() else ""),
            encoding="utf-8")
        say(f"   exit {orch['exit']}: {(_clean(orch['stdout']).strip().splitlines() or [''])[-1]}")

    tot = {k: sum(r[k] for r in results) for k in ("passed", "failed", "error", "skipped", "xfailed")}
    green = sum(r["demo_exit"] in (0, "n/a") and r["selftest_exit"] in (0, "n/a") and r["pytest_exit"] == 0 for r in results)
    say(f"\n{green}/{len(results)} templates fully green | {tot['passed']} tests passed, {tot['failed']} failed, "
        f"{tot['error']} errors | {round(time.perf_counter() - t_start, 1)} s total")

    md = ["# Orchestrator sample run", "",
          "Generated by `python orchestrator/make_sample_runs.py`. Each template ran in its own process with the template",
          "folder as working directory (as it would in a standalone copy). Per-template detail: `templates/<template>/sample_run/`.", "",
          f"**{green}/{len(results)} templates green; {tot['passed']} tests passed, {tot['failed']} failed, {tot['error']} errors.**", "",
          "| Template | Demo | Selftest | pytest passed / failed / errors | Final tables | Demo s | pytest s |",
          "|---|---|---|---|---|---|---|"]
    for r in results:
        md.append(f"| [{r['template']}](../../templates/{r['template']}/sample_run/README.md) | "
                  f"{'OK' if r['demo_exit'] == 0 else r['demo_exit']} | {r['selftest_pass']} PASS / {r['selftest_fail']} FAIL | "
                  f"{r['passed']} / {r['failed']} / {r['error']} | {r['final_tables']} (+{r['other_outputs']} other) | "
                  f"{r['demo_seconds']} | {r['pytest_seconds']} |")
    md += ["", "| File | What it is |", "|---|---|",
           "| `RUN_LOG.txt` | console output of this run |",
           "| `summary.csv` | the table above as CSV |",
           "| `all_test_results.csv` | every template's pytest rows (template, file, test, outcome, seconds, message) |",
           "| `orchestrator_selftests.txt` | `python -m pytest orchestrator`: discovery, runner, report, independence and method-contract tests |",
           "", "The pass/fail **status board** for routine runs is `../run_status/LATEST.md` (written by `run_all_tests.py`).", ""]
    (out / "README.md").write_text("\n".join(md), encoding="utf-8")
    (out / "summary.md").write_text("\n".join(md[:md.index("| File | What it is |")]), encoding="utf-8")
    (out / "RUN_LOG.txt").write_text("\n".join(console) + "\n", encoding="utf-8")
    all_ok = green == len(results) and (orch is None or orch["exit"] == 0)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
