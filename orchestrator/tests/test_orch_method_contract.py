"""
Method contract, checked against the REAL repository (stdlib only; template code is parsed, never imported).

Every template README has a "Method choices" table: one row per analysis step, with a STANDARD
column and an ALTERNATIVE column. This file enforces that the table is not just prose:

C6  every row names a standard AND an alternative (no "—" placeholders)
C7  each of those cells names at least one function (in backticks) that is DEFINED in the
    template's own package - so the README can't drift from the code
C8  every function named in those cells is exercised by the template's tests/ (by name), so the
    orchestrator run covers both sides of every method choice
C9  every new run artefact folder (sample_run/) is documented in the template README

Run:  python -m pytest orchestrator
"""
import ast
import re
from pathlib import Path

import pytest

ORCH = Path(__file__).resolve().parents[1]
REPO = ORCH.parent
TEMPLATES = REPO / "templates"

TICK = re.compile(r"`([^`]+)`")
IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*")


def template_dirs():
    return sorted(d for d in TEMPLATES.iterdir() if d.is_dir() and re.match(r"^t\d{2}_", d.name)) \
        if TEMPLATES.exists() else []


def method_rows(readme: Path) -> list[tuple[str, str, str]]:
    """(step, standard cell, alternative cell) for each data row of the 'Method choices' table."""
    rows, inside, seen_sep = [], False, False
    for line in readme.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            inside = "method choices" in line.lower()
            seen_sep = False
            continue
        if not inside or not line.startswith("|"):
            continue
        if re.match(r"^\|\s*-{3,}", line):
            seen_sep = True
            continue
        if not seen_sep:                      # header row
            continue
        cells = [c.strip() for c in line.replace("\\|", "/").strip().strip("|").split("|")]
        if len(cells) >= 3:
            rows.append((cells[0], cells[1], cells[2]))
    return rows


def package_functions(tdir: Path) -> set[str]:
    """Every function defined in the template's own package folder(s) (not tests, not run.py)."""
    names = set()
    for pkg in tdir.iterdir():
        if pkg.is_dir() and (pkg / "__init__.py").exists() and pkg.name != "tests":
            for py in pkg.glob("*.py"):
                for node in ast.walk(ast.parse(py.read_text(encoding="utf-8"))):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        names.add(node.name)
    return names


def cell_functions(cell: str, defined: set[str]) -> set[str]:
    """Functions named in backticks in a table cell, e.g. `its_segmented(se_method="hac")` -> its_segmented."""
    out = set()
    for tok in TICK.findall(cell):
        m = IDENT.match(tok.strip())
        if m and m.group(0) in defined:
            out.add(m.group(0))
    return out


def _tests_text(tdir: Path) -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in (tdir / "tests").rglob("*.py"))


CASES = [d for d in template_dirs() if (d / "README.md").exists()]


@pytest.mark.parametrize("tdir", CASES, ids=[d.name[:3] for d in CASES])
def test_method_table_has_standard_and_alternative_for_every_step(tdir):
    rows = method_rows(tdir / "README.md")
    assert rows, f"{tdir.name}: README has no 'Method choices' table"
    defined = package_functions(tdir)
    problems = []
    for step, std, alt in rows:
        for label, cell in (("standard", std), ("alternative", alt)):
            if cell in ("", "—", "-") or cell.startswith("— "):
                problems.append(f"{step!r}: {label} is a placeholder")
            elif not cell_functions(cell, defined):
                problems.append(f"{step!r}: {label} names no function defined in the package: {cell[:80]!r}")
    assert not problems, f"{tdir.name}:\n  " + "\n  ".join(problems)


@pytest.mark.parametrize("tdir", CASES, ids=[d.name[:3] for d in CASES])
def test_every_method_choice_is_exercised_by_the_template_tests(tdir):
    defined = package_functions(tdir)
    text = _tests_text(tdir)
    named = set()
    for _, std, alt in method_rows(tdir / "README.md"):
        named |= cell_functions(std, defined) | cell_functions(alt, defined)
    untested = sorted(f for f in named if not re.search(rf"\b{re.escape(f)}\b", text))
    assert not untested, f"{tdir.name}: method functions never called in tests/: {untested}"


@pytest.mark.parametrize("tdir", CASES, ids=[d.name[:3] for d in CASES])
def test_sample_run_folder_is_documented(tdir):
    if not (tdir / "sample_run").exists():
        pytest.skip("no sample_run/ yet (python orchestrator/make_sample_runs.py creates it)")
    assert "sample_run" in (tdir / "README.md").read_text(encoding="utf-8"), \
        f"{tdir.name}: sample_run/ exists but the README doesn't mention it"
    for f in ("RUN_LOG.txt", "test_results.csv", "README.md"):
        assert (tdir / "sample_run" / f).exists(), f"{tdir.name}: sample_run/{f} missing"


def test_parser_on_a_known_table(tmp_path):
    md = tmp_path / "README.md"
    md.write_text("# x\n## Method choices\n| Step | Standard | Alternative | When |\n|---|---|---|---|\n"
                  "| A | `f(a=1)` text | `g` or `h` | w \\| z |\n| B | — | `g` | w |\n## Next\n| no | table | here |\n",
                  encoding="utf-8")
    rows = method_rows(md)
    assert rows == [("A", "`f(a=1)` text", "`g` or `h`"), ("B", "—", "`g`")]
    assert cell_functions(rows[0][1], {"f", "g"}) == {"f"} and cell_functions(rows[0][2], {"g"}) == {"g"}
