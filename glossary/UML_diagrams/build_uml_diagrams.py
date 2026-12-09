"""Build one draw.io UML diagram per template, plus a toolkit overview.

    python glossary/UML_diagrams/build_uml_diagrams.py

Structure (modules, public functions, Config fields, spec folders) is read from
each template's code with `ast`, so re-running after a code change keeps the
diagrams honest. Method roles and extension points come from extensions.py.
Standard library only, like the orchestrator.
"""
from __future__ import annotations

import ast
import html
import math
import os
import re
import shutil
import subprocess
from pathlib import Path
from xml.sax.saxutils import quoteattr

from extensions import EXTENSIONS, NEW_TEMPLATES, ROLES

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TEMPLATES = REPO / "templates"

# ---------------------------------------------------------------- styles
FILL = {"S": "#dae8fc", "A": "#ffe6cc", "N": "#f8cecc", "": "none"}
TAG = {"S": "[S] ", "A": "[A] ", "N": "[naive] ", "": ""}
EXT_FILL = {"model": "#d5e8d4", "alternative": "#fff2cc", "loader": "#e1d5e7",
            "check": "#f5f5f5", "spec": "#e6f2ff", "module": "#d5e8d4"}
SWIM = ("swimlane;fontStyle=0;align=center;verticalAlign=top;childLayout=stackLayout;horizontal=1;"
        "startSize={start};horizontalStack=0;resizeParent=1;resizeParentMax=0;resizeLast=0;"
        "collapsible=0;marginBottom=0;html=1;whiteSpace=wrap;fillColor={fill};strokeColor={stroke};"
        "rounded=0;shadow=0;{extra}")
ROW = ("text;strokeColor=none;fillColor={fill};align=left;verticalAlign=top;spacingLeft=4;"
       "spacingRight=4;overflow=hidden;rotatable=0;points=[[0,0.5],[1,0.5]];portConstraint=eastwest;"
       "html=1;whiteSpace=wrap;fontSize=11;fontFamily=Consolas;{extra}")
SEP = ("line;strokeWidth=1;fillColor=none;align=left;verticalAlign=middle;spacingTop=-1;spacingLeft=3;"
       "spacingRight=3;rotatable=0;labelPosition=right;points=[];portConstraint=eastwest;")
ROW_H = 18
LINE_H = 16  # px per wrapped line; 14 clipped Consolas underscores under the next row's fill
CHAR_W = 6.6  # Consolas 11px


class Diagram:
    def __init__(self, name: str):
        self.name = name
        self.cells: list[str] = []
        self.geo: dict[str, tuple] = {}
        self.n = 1

    def _id(self) -> str:
        self.n += 1
        return f"c{self.n}"

    def vertex(self, value, style, x, y, w, h, parent="1") -> str:
        cid = self._id()
        self.geo[cid] = (x, y, w, h)
        self.cells.append(
            f'<mxCell id="{cid}" value={quoteattr(value)} style={quoteattr(style)} vertex="1" '
            f'parent="{parent}"><mxGeometry x="{x:.0f}" y="{y:.0f}" width="{w:.0f}" height="{h:.0f}" '
            f'as="geometry"/></mxCell>')
        return cid

    def edge(self, src, dst, label="", style="", points=(), label_near_source=None) -> str:
        """label_near_source=(dx, dy): pin the label at the source end, shifted by (dx, dy) px,
        instead of the edge midpoint (which can land on a frame border or a box)."""
        cid = self._id()
        base = ("edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=open;endSize=10;"
                "dashed=1;fontSize=10;labelBackgroundColor=#ffffff;")
        geo = ('<mxGeometry x="-1" relative="1" as="geometry">'
               f'<mxPoint x="{label_near_source[0]}" y="{label_near_source[1]}" as="offset"/>'
               if label_near_source else '<mxGeometry relative="1" as="geometry">')
        self.cells.append(
            f'<mxCell id="{cid}" value={quoteattr(label)} style={quoteattr(base + style)} edge="1" '
            f'parent="1" source="{src}" target="{dst}">{geo}'
            + ('<Array as="points">' + "".join(f'<mxPoint x="{x:.0f}" y="{y:.0f}"/>' for x, y in points)
               + '</Array>' if points else "")
            + '</mxGeometry></mxCell>')
        return cid

    def text(self, value, x, y, w, h, extra=""):
        return self.vertex(value, "text;html=1;whiteSpace=wrap;align=left;verticalAlign=top;" + extra,
                           x, y, w, h)

    def uml_box(self, header, rows, x, y, w, fill="#ffffff", stroke="#000000", extra="",
                start=40, sections=None):
        """rows: list of (text, row_fill) ; sections: indices before which a separator goes."""
        sections = set(sections or [])
        heights = []
        for txt, _ in rows:
            plain = re.sub(r"<[^>]+>", "", txt)
            lines = max(1, math.ceil(len(html.unescape(plain)) * CHAR_W / (w - 12)))
            heights.append(lines * LINE_H + 4)
        total = start + sum(heights) + 8 * len(sections) + 4
        box = self.vertex(header, SWIM.format(start=start, fill=fill, stroke=stroke, extra=extra),
                          x, y, w, total)
        cy = start
        for i, ((txt, rf), h) in enumerate(zip(rows, heights)):
            if i in sections:
                self.vertex("", SEP, 0, cy, w, 8, parent=box)
                cy += 8
            self.vertex(txt, ROW.format(fill=FILL.get(rf, rf), extra=""), 0, cy, w, h, parent=box)
            cy += h
        return box, total

    def xml(self) -> str:
        body = "\n        ".join(self.cells)
        return f"""<mxfile host="drawio" type="device">
  <diagram name={quoteattr(self.name)} id="{re.sub(r'[^a-z0-9]', '', self.name.lower())[:20]}">
    <mxGraphModel dx="1600" dy="1000" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="0" pageScale="1" pageWidth="2100" pageHeight="1600" math="0" shadow="0">
      <root>
        <mxCell id="0"/>
        <mxCell id="1" parent="0"/>
        {body}
      </root>
    </mxGraphModel>
  </diagram>
</mxfile>
"""


# ---------------------------------------------------------------- code reading
def esc(s: str) -> str:
    return html.escape(s, quote=False)


def short_sig(fn: ast.FunctionDef, limit=58) -> str:
    args = [a.arg for a in fn.args.args]
    sig = f"{fn.name}({', '.join(args)})"
    return sig if len(sig) <= limit else sig[: limit - 2] + "…)"


def read_module(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")]
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
    return funcs, classes


def class_fields(cls: ast.ClassDef):
    out = []
    for s in cls.body:
        if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name):
            ann = ast.unparse(s.annotation)
            val = ast.unparse(s.value) if s.value is not None else ""
            if len(val) > 22:
                val = val[:20] + "…"
            out.append(f"{s.target.id}: {ann}" + (f" = {val}" if val else ""))
    return out


def readme_rows():
    """ID -> (area, headline) from the top-level README template table."""
    rows = {}
    for line in (REPO / "README.md").read_text(encoding="utf-8").splitlines():
        m = re.match(r"\|\s*(t\d\d)\s*\|\s*\[([^\]]+)\][^|]*\|\s*([^|]+)\|\s*([^|]+)\|", line)
        if m:
            rows[m.group(1)] = (m.group(3).strip(), m.group(4).strip())
    return rows


# ---------------------------------------------------------------- per-template diagram
# 110 px gutters between columns: wide enough for an edge label ("«generate / load»",
# "DataFrames", "results checked") to sit in empty space instead of on a box's text.
COL = {"new": (40, 330), "data": (480, 360), "methods": (950, 480), "checks": (1540, 380),
       "spec": (2030, 330)}
RIGHT = COL["spec"][0] + COL["spec"][1]
SKIP_DIRS = {"tests", "data", "outputs", "sample_run", "__pycache__", ".pytest_cache"}


def build_template(tdir: Path, meta) -> Diagram:
    tid, pkg_name = tdir.name.split("_", 1)
    pkg = tdir / pkg_name
    roles = ROLES.get(tid, {})
    role_of = {f: r for r, fs in roles.items() for f in fs}
    area, headline = meta.get(tid, ("", ""))
    d = Diagram(f"{tdir.name} UML")

    # title + legend
    d.text(f"<font style='font-size:22px'><b>{esc(tdir.name)}</b></font>"
           f"<br><font color='#555555'>{esc(area)} · standard vs. alternative: {esc(headline)}</font>"
           f"<br><font color='#777777' style='font-size:11px'>UML class/component view generated from the "
           f"code by glossary/UML_diagrams/build_uml_diagrams.py · green dashed lane = extension points</font>",
           20, 10, 1500, 70)
    legend = [("[S] standard method (README default)", "S"), ("[A] alternative method", "A"),
              ("[naive] shown only to expose bias", "N"), ("helper / shared step", "")]
    d.uml_box("<b>Legend</b>", legend, COL["spec"][0], 10, 330, start=26)

    y0 = 110
    ids, bottoms = {}, {}

    # package frame (drawn first so it sits behind)
    # Tab is sized to its label so the label never spills over the routing tracks below it.
    tab_w = int(len(f"package {pkg_name}  (templates/{tdir.name})") * 7.2) + 30
    frame = d.vertex(f"<b>package {esc(pkg_name)}</b>  (templates/{esc(tdir.name)})",
                     "shape=folder;fontStyle=0;spacingTop=4;tabWidth=" + str(tab_w) + ";tabHeight=24;"
                     "tabPosition=left;html=1;verticalAlign=top;align=left;spacingLeft=10;"
                     "fillColor=#fafafa;strokeColor=#999999;dashed=0;", 20, y0 - 10, RIGHT, 100)

    # column A: run.py, Config, small modules
    x, w = COL["new"]
    run_rows = [("python run.py → full demo, writes outputs/", ""),
                ("python run.py --selftest → plain asserts", "")]
    if (tdir / "run.py").exists():
        rfuncs, _ = read_module(tdir / "run.py")
        run_rows += [("+ " + esc(short_sig(f, 40)), "") for f in rfuncs]
    ids["run"], h = d.uml_box("«entrypoint»<br><b>run.py</b>", run_rows, x, y0 + 40, w,
                              fill="#f5f5f5", stroke="#666666")
    cy = y0 + 40 + h + 30
    _, ccls = read_module(pkg / "config.py")
    cfg = next(c for c in ccls if c.name == "Config")
    ids["config"], h = d.uml_box("«dataclass»<br><b>Config</b>  (config.py)",
                                 [(esc(f), "") for f in class_fields(cfg)], x, cy, w,
                                 fill="#fff9e6", stroke="#b8860b")
    cy += h + 30
    extra_mods = [p for p in sorted(pkg.glob("*.py"))
                  if p.name not in {"__init__.py", "config.py", "data.py", "methods.py", "checks.py"}]
    for p in extra_mods:
        funcs, _ = read_module(p)
        rows = [("+ " + esc(short_sig(f, 44)), "") for f in funcs] or [("(no public API)", "")]
        if p.stem == "sqltwin":
            rows.append(("→ executes sql/*.sql on DuckDB; tests assert parity with methods.py", ""))
        mid, h = d.uml_box(f"«module»<br><b>{esc(p.name)}</b>", rows, x, cy, w)
        ids[p.stem] = mid
        cy += h + 20
    bottoms["new"] = cy

    # column B: data.py
    x, w = COL["data"]
    funcs, _ = read_module(pkg / "data.py") if (pkg / "data.py").exists() else ([], [])
    gen =[f for f in funcs if f.name.startswith(("generate", "sample", "lag_pattern", "luhn",
                                                  "to_delta", "cross_section", "practice_panel",
                                                  "its_series", "immortal", "truncated", "raw_mean"))]
    load = [f for f in funcs if f not in gen]
    rows = [("+ " + esc(short_sig(f, 52)), "") for f in gen]
    rows += [("+ " + esc(short_sig(f, 52)), "") for f in load]
    ids["data"], h = d.uml_box("«module»<br><b>data.py</b>  seeded synthetic + public loaders",
                               rows or [("(no data.py — inputs are Config parameters)", "")], x, y0 + 40, w,
                               sections=[len(gen)] if gen and load else None)
    bottoms["data"] = y0 + 40 + h + 20

    # column C: methods.py
    x, w = COL["methods"]
    funcs, _ = read_module(pkg / "methods.py")
    order = {"S": 0, "A": 1, "N": 2, "": 3}
    funcs = sorted(funcs, key=lambda f: order[role_of.get(f.name, "")])
    rows, breaks, prev = [], [], None
    for f in funcs:
        r = role_of.get(f.name, "")
        if prev is not None and r != prev:
            breaks.append(len(rows))
        rows.append((TAG[r] + "+ " + esc(short_sig(f, 62)), r))
        prev = r
    ids["methods"], h = d.uml_box("«module»<br><b>methods.py</b>  the analysis", rows, x, y0 + 40, w,
                                  sections=breaks)
    bottoms["methods"] = y0 + 40 + h + 20

    # column D: Finding + checks.py
    x, w = COL["checks"]
    funcs, classes = read_module(pkg / "checks.py")
    finding = next((c for c in classes if c.name == "Finding"), None)
    cy = y0 + 40
    if finding:
        ids["finding"], h = d.uml_box("«dataclass»<br><b>Finding</b>",
                                      [(esc(f), "") for f in class_fields(finding)], x, cy, w,
                                      fill="#fff9e6", stroke="#b8860b")
        cy += h + 40
    ids["checks"], h = d.uml_box("«module»<br><b>checks.py</b>  data-quality & assumption checks",
                                 [("+ " + esc(short_sig(f, 52)), "") for f in funcs], x, cy, w)
    bottoms["checks"] = cy + h + 20

    # column E: spec / sql folders
    x, w = COL["spec"]
    cy = y0 + 40
    spec_ids = []
    for sub in sorted(p for p in tdir.iterdir() if p.is_dir() and p.name not in SKIP_DIRS
                      and p.name != pkg_name and not p.name.startswith(".")):
        files = sorted(f.name for f in sub.iterdir() if f.is_file() and not f.name.startswith("."))
        if not files:
            continue
        kind = "SQL twin (DuckDB)" if sub.name == "sql" else "spec / reference files"
        sid, h = d.uml_box(f"«folder»<br><b>{esc(sub.name)}/</b>  {kind}",
                           [(esc(f), "") for f in files], x, cy, w, fill="#eef5ff", stroke="#6c8ebf")
        ids["dir_" + sub.name] = sid
        spec_ids.append(sid)
        cy += h + 20
    loose = sorted(f.name for f in tdir.glob("*.y*ml") if f.name != "template.yaml")
    loose += sorted(f.name for f in tdir.glob("*.md") if f.name != "README.md")
    if loose:
        sid, h = d.uml_box("«files»<br><b>template root</b>  specs", [(esc(f), "") for f in loose],
                           x, cy, w, fill="#eef5ff", stroke="#6c8ebf")
        spec_ids.append(sid)
        ids["dir_root"] = sid
        cy += h + 20
    oid, h = d.uml_box("«artifact»<br><b>outputs/</b>", [("CSV / PNG written by run.py (gitignored)", "")],
                       x, cy, w, fill="#f5f5f5", stroke="#666666", start=40)
    ids["outputs"] = oid
    cy += h + 20
    if (tdir / "sample_run").is_dir():
        _, h = d.uml_box("«artifact»<br><b>sample_run/</b>",
                         [("committed copy of one run: RUN_LOG.txt, test results, final_tables/", "")],
                         x, cy, w, fill="#f5f5f5", stroke="#666666", start=40)
        cy += h + 20
    bottoms["spec"] = cy

    # internal dependencies: two tracks between the package tab (ends y0+14) and the boxes (y0+40)
    rx, ry, rw, rh = d.geo[ids["run"]]
    mx, my, mw, mh = d.geo[ids["methods"]]
    dx, dy, dw, dh = d.geo[ids["data"]]
    d.edge(ids["run"], ids["config"], "«reads»")
    d.edge(ids["run"], ids["data"], "«generate / load»", "exitX=1;exitY=0.5;entryX=0;entryY=0.5;")
    d.edge(ids["run"], ids["methods"], "«calls»", "exitX=0.75;exitY=0;entryX=0.25;entryY=0;",
           points=[(rx + rw * 0.75, y0 + 31), (mx + mw * 0.25, y0 + 31)])
    d.edge(ids["data"], ids["methods"], "DataFrames", "exitX=1;exitY=0.5;entryX=0;entryY=0.5;"
           "endArrow=block;endFill=1;dashed=0;")
    if "finding" in ids:
        d.edge(ids["checks"], ids["finding"], "«creates» list[Finding]", "exitX=0.5;exitY=0;entryX=0.5;"
               "entryY=1;endArrow=diamond;endFill=0;")
    d.edge(ids["methods"], ids["checks"], "results checked", "exitX=1;exitY=0.5;entryX=0;entryY=0.5;")
    for k in ("dir_measures", "dir_reference", "dir_contracts", "dir_instruments", "dir_root",
              "dir_models"):
        if k in ids:
            sx, sy, sw, sh = d.geo[ids[k]]
            d.edge(ids["data"], ids[k], "«loads»", "exitX=0.75;exitY=0;entryX=0;entryY=0.15;",
                   points=[(dx + dw * 0.75, y0 + 21), (sx - 30, y0 + 21), (sx - 30, sy + sh * 0.15)])
            break

    # extension lanes
    content_bottom = max(bottoms.values())
    lane_y = content_bottom + 70
    lanes = {}
    for ext in EXTENSIONS.get(tid, []):
        lanes.setdefault(ext[0], []).append(ext)
    lane_target = {"new": "run", "data": "data", "methods": "methods", "checks": "checks",
                   "spec": spec_ids[0] if spec_ids else "outputs"}
    lane_title = {"new": "new module in package", "data": "extends data.py (new loaders)",
                  "methods": "extends methods.py (new models)", "checks": "extends checks.py",
                  "spec": "new spec files (no code)"}
    lane_max = lane_y
    for lane, exts in lanes.items():
        x, w = COL[lane]
        cy = lane_y + 40
        boxes = []
        for (_, stereo, name, sig, use, pairs) in exts:
            rows = [("+ " + esc(sig), "")]
            rows.append(("<i>Use:</i> " + esc(use), ""))
            if pairs:
                rows.append(("<i>Pairs with:</i> " + esc(pairs), ""))
            bid, h = d.uml_box(f"«{stereo}»<br><b>{esc(name)}</b>", rows, x + 10, cy, w - 20,
                               fill=EXT_FILL[stereo], stroke="#82b366", extra="dashed=1;")
            boxes.append(bid)
            cy += h + 14
        lane_h = cy - lane_y + 6
        lane_id = d.vertex(f"<b>EXTENSION POINT</b> · {esc(lane_title[lane])}",
                           "rounded=1;arcSize=2;dashed=1;dashPattern=8 4;strokeColor=#82b366;strokeWidth=2;"
                           "fillColor=#f3faf0;html=1;verticalAlign=top;align=left;spacingLeft=10;"
                           "spacingTop=6;fontColor=#2d6a2d;",
                           x, lane_y, w, lane_h)
        # lane must sit behind its boxes: move it before the first box cell
        lane_cell = d.cells.pop()
        first = next(i for i, c in enumerate(d.cells) if f'id="{boxes[0]}"' in c)
        d.cells.insert(first, lane_cell)
        tgt = ids.get(lane_target[lane], lane_target[lane])
        if lane in ("data", "methods", "checks"):
            # label pinned 28 px above the lane, in the empty gap below the package frame
            d.edge(lane_id, tgt, "«extends»", "exitX=0.5;exitY=0;entryX=0.5;entryY=1;strokeColor=#2d6a2d;"
                   "fontColor=#2d6a2d;endArrow=block;endFill=0;edgeStyle=none;strokeWidth=2;",
                   label_near_source=(0, -28))
        elif lane == "spec":
            # Unlabelled (the lane title says it); goes up below the package frame, then along the
            # right of the spec column, so it never runs across a box or its text.
            sx, sy, sw, sh = d.geo[tgt]
            d.edge(lane_id, tgt, "", "exitX=0.5;exitY=0;entryX=1;entryY=0.5;strokeColor=#2d6a2d;"
                   "fontColor=#2d6a2d;endArrow=block;endFill=0;strokeWidth=2;",
                   points=[(x + w / 2, lane_y - 30), (RIGHT + 30, lane_y - 30), (RIGHT + 30, sy + sh / 2)])
        else:
            # Unlabelled (the arrow into run.py says it); runs in the 20 px margin
            # between the package frame (x=20) and the boxes (x=40) so it never crosses text.
            rx, ry, rw, rh = d.geo[ids["run"]]
            d.edge(lane_id, ids["run"], "", "exitX=0;exitY=0.1;entryX=0;entryY=0.5;"
                   "strokeColor=#2d6a2d;fontColor=#2d6a2d;endArrow=block;endFill=0;strokeWidth=2;",
                   points=[(30, lane_y + lane_h * 0.1), (30, ry + rh / 2)])
        lane_max = max(lane_max, lane_y + lane_h)

    # how-to note at the bottom
    d.text("<b>How to add an extension</b>: put the new function in the lane's module with a "
           "STANDARD/ALTERNATIVE docstring, add its knobs to <code>Config</code>, a <code>check_*</code> "
           "returning <code>Finding</code> for its assumptions, and a test in <code>tests/</code> that compares "
           "it with the current method on the seeded data (docs/ADDING_A_TEMPLATE.md, docs/CONVENTIONS.md §2). "
           "Templates never import each other — copy helpers, as prep.py does from t00.",
           40, lane_max + 20, 1600, 50, "fontSize=12;fontColor=#444444;")

    # resize package frame to wrap the code columns
    d.cells[[i for i, c in enumerate(d.cells) if f'id="{frame}"' in c][0]] = d.cells[
        [i for i, c in enumerate(d.cells) if f'id="{frame}"' in c][0]].replace(
        'height="100"', f'height="{content_bottom - y0 + 20:.0f}"')
    return d


# ---------------------------------------------------------------- overview
GROUPS = [
    ("Data foundation", ["t00"]),
    ("Population health & risk", ["t01", "t02", "t03", "t04"]),
    ("Health economics & VBC", ["t05", "t06", "t07", "t08"]),
    ("Evidence generation", ["t09", "t10", "t11", "t12"]),
    ("Performance & operations", ["t13", "t14", "t15"]),
]
HANDOFFS = [("t00", "t01", "prep.py copied"), ("t00", "t05", "prep.py copied"),
            ("t02", "t05", "RAF for risk-adjusted PMPM"), ("t03", "t06", "who to enrol"),
            ("t04", "t07", "quality gate"), ("t05", "t07", "PMPM / benchmark"),
            ("t08", "t05", "completed claims"), ("t09", "t10", "design → analysis"),
            ("t10", "t06", "causal method"), ("t11", "t03", "time-to-event risk"),
            ("t13", "t04", "provider measures"), ("t14", "t09", "experiment readout")]

# Overview grid: group g sits at x = 30 + g*GSTEP; boxes are inset 15 px; row r at y = 145 + r*RSTEP.
# Arrows never cross a box: they run in the vertical gutters between groups (gut) and in the
# horizontal channels between rows (chan). Each arrow carries a numbered badge; the labels are
# listed in the hand-off key, so no label text ever sits on a box or on another line.
GSTEP, GW, RSTEP = 400, 320, 130


def build_overview(dirs, meta) -> Diagram:
    d = Diagram("Toolkit overview")
    d.text("<font style='font-size:22px'><b>healthcare_codebase_temps — toolkit overview</b></font><br>"
           "<font color='#555555'>16 standalone templates. Numbered arrows are <i>conceptual hand-offs</i> "
           "(outputs of one feed the next, or helpers are copied; see the key) — templates never import "
           "each other. Dashed green boxes: candidate new templates that would extend the portfolio.</font>",
           20, 10, 1900, 60)
    names = {p.name.split("_", 1)[0]: p.name for p in dirs}
    col_of = {t: g for g, (_, tids) in enumerate(GROUPS) for t in tids}
    row_of = {t: i for _, tids in GROUPS for i, t in enumerate(tids)}
    n_rows = max(len(t) for _, t in GROUPS)

    # boxes first (their heights decide where the channels go); group frames inserted behind later
    ids = {}
    for g, (_, tids) in enumerate(GROUPS):
        for t in tids:
            ids[t], _ = d.uml_box(f"<b>{esc(names[t])}</b>", [(esc(meta.get(t, ('', ''))[1]), "")],
                                  30 + g * GSTEP + 15, 145 + row_of[t] * RSTEP, GW - 30,
                                  fill="#dae8fc", stroke="#6c8ebf", start=26)
    geo = {t: d.geo[i] for t, i in ids.items()}
    row_bottom = [max(y + h for t, (x, y, w, h) in geo.items() if row_of[t] == r) for r in range(n_rows)]

    def gut(g, k):          # k-th vertical track in the gutter right of group g (k = 1, 2, 3)
        return 30 + g * GSTEP + GW + 25 * k - 10

    def chan(r, k):         # k-th horizontal track in the channel below row r
        return row_bottom[r] + 14 * k

    def L(t, f): x, y, w, h = geo[t]; return (x, y + f * h)
    def R(t, f): x, y, w, h = geo[t]; return (x + w, y + f * h)
    def T(t, f): x, y, w, h = geo[t]; return (x + f * w, y)
    def B(t, f): x, y, w, h = geo[t]; return (x + f * w, y + h)
    def X(t, f): x, y, w, h = geo[t]; return x + f * w
    def Y(t, f): x, y, w, h = geo[t]; return y + f * h

    right_margin = 30 + (len(GROUPS) - 1) * GSTEP + GW + 20
    routes = {
        ("t00", "t01"): [R("t00", .5), L("t01", .5)],
        ("t00", "t05"): [B("t00", .5), (X("t00", .5), chan(0, 2)), (X("t05", .2), chan(0, 2)), B("t05", .2)],
        ("t02", "t05"): [R("t02", .55), (gut(1, 1), Y("t02", .55)), (gut(1, 1), Y("t05", .55)), L("t05", .55)],
        ("t03", "t06"): [R("t03", .35), (gut(1, 2), Y("t03", .35)), (gut(1, 2), Y("t06", .75)), L("t06", .75)],
        ("t04", "t07"): [R("t04", .5), (gut(1, 1), Y("t04", .5)), (gut(1, 1), Y("t07", .75)), L("t07", .75)],
        ("t05", "t07"): [R("t05", .3), (gut(2, 2), Y("t05", .3)), (gut(2, 2), Y("t07", .3)), R("t07", .3)],
        ("t08", "t05"): [R("t08", .5), (gut(2, 1), Y("t08", .5)), (gut(2, 1), Y("t05", .75)), R("t05", .75)],
        ("t09", "t10"): [B("t09", .5), T("t10", .5)],
        ("t10", "t06"): [L("t10", .5), R("t06", .5)],
        ("t11", "t03"): [B("t11", .3), (X("t11", .3), chan(2, 1)), (X("t03", .7), chan(2, 1)), B("t03", .7)],
        ("t13", "t04"): [R("t13", .5), (right_margin, Y("t13", .5)), (right_margin, chan(n_rows - 1, 2)),
                         (X("t04", .5), chan(n_rows - 1, 2)), B("t04", .5)],
        ("t14", "t09"): [L("t14", .5), (gut(3, 2), Y("t14", .5)), (gut(3, 2), Y("t09", .5)), R("t09", .5)],
    }
    # (source, target) whose badge sits on a different segment than the longest one, to keep
    # badges apart: index of the segment to use.
    badge_seg = {("t00", "t05"): (1, .5), ("t11", "t03"): (1, .5), ("t13", "t04"): (3, .5),
                 ("t05", "t07"): (1, .25)}

    key_rows = []
    for n, (a, b, lbl) in enumerate(HANDOFFS, 1):
        pts = routes[(a, b)]
        (ax, ay, aw, ah), (bx, by, bw, bh) = geo[a], geo[b]
        (sx, sy), (tx, ty) = pts[0], pts[-1]
        d.edge(ids[a], ids[b], "",
               f"edgeStyle=none;rounded=0;dashed=0;strokeColor=#7a7a7a;strokeWidth=1.5;"
               f"exitX={(sx - ax) / aw:.3f};exitY={(sy - ay) / ah:.3f};exitPerimeter=0;"
               f"entryX={(tx - bx) / bw:.3f};entryY={(ty - by) / bh:.3f};entryPerimeter=0;",
               points=pts[1:-1])
        segs = list(zip(pts, pts[1:]))
        longest = max(range(len(segs)), key=lambda j: abs(segs[j][1][0] - segs[j][0][0])
                      + abs(segs[j][1][1] - segs[j][0][1]))
        i, f = badge_seg.get((a, b), (longest, .5))
        (p0x, p0y), (p1x, p1y) = segs[i]
        d.vertex(str(n), "ellipse;html=1;whiteSpace=wrap;fillColor=#ffffff;strokeColor=#555555;fontSize=10;"
                 "fontStyle=1;align=center;verticalAlign=middle;",
                 p0x + f * (p1x - p0x) - 9, p0y + f * (p1y - p0y) - 9, 18, 18)
        key_rows.append((f"{n:>2}  {a} → {b}: {esc(lbl)}", ""))

    # group frames, drawn behind everything (inserted at the front of the cell list)
    frame_bottom = chan(n_rows - 1, 3) + 10
    frames = []
    for g, (gname, _) in enumerate(GROUPS):
        d.vertex(f"<b>{esc(gname)}</b>", "rounded=1;arcSize=3;html=1;verticalAlign=top;fillColor=#fafafa;"
                 "strokeColor=#999999;fontSize=13;spacingTop=6;", 30 + g * GSTEP, 100, GW, frame_bottom - 100)
        frames.append(d.cells.pop())
    title = d.cells.pop(0)
    d.cells[:0] = [title] + frames

    # hand-off key: in the empty space under t00 (the one-box group)
    kx, ky, kw, kh = geo["t00"]
    d.uml_box("<b>Hand-offs</b> (numbered arrows)", key_rows, kx, 145 + RSTEP, kw, start=26,
              fill="#ffffff", stroke="#999999")

    y = frame_bottom + 50
    d.text("<b>EXTENSION POINT · new templates</b>", 30, y, 600, 24, "fontColor=#2d6a2d;fontSize=14;")
    step = (len(GROUPS) * GSTEP - 80) / len(NEW_TEMPLATES)
    for i, (name, use, pairs) in enumerate(NEW_TEMPLATES):
        rows = [("<i>Use:</i> " + esc(use), "")]
        if pairs:
            rows.append(("<i>Pairs with:</i> " + esc(pairs), ""))
        d.uml_box(f"«proposed template»<br><b>{esc(name)}</b>", rows, 30 + i * step, y + 35, step - 20,
                  fill="#d5e8d4", stroke="#82b366", extra="dashed=1;")
    d.text("Each new template copies <code>templates/_skeleton</code> and follows docs/ADDING_A_TEMPLATE.md; "
           "the orchestrator discovers it by folder name with no registration.", 30, y + 200, 1500, 30,
           "fontSize=12;fontColor=#444444;")
    return d


def main():
    meta = readme_rows()
    dirs = sorted(p for p in TEMPLATES.iterdir() if p.is_dir() and re.match(r"t\d\d_", p.name))
    written = []
    out = HERE / "00_toolkit_overview.drawio"
    out.write_text(build_overview(dirs, meta).xml(), encoding="utf-8")
    written.append(out)
    for t in dirs:
        out = HERE / f"{t.name}.drawio"
        out.write_text(build_template(t, meta).xml(), encoding="utf-8")
        written.append(out)
    for p in written:
        print("wrote", p.relative_to(REPO))
    export_svgs(written)


# ---------------------------------------------------------------- svg export
# GitHub shows .drawio files as raw XML, so each diagram is also exported to
# svg/ for the README. Needs draw.io desktop; skipped with a note if missing.
DRAWIO_EXE = [
    Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/draw.io/draw.io.exe",
    Path(os.environ.get("ProgramFiles", "")) / "draw.io/draw.io.exe",
    Path("/Applications/draw.io.app/Contents/MacOS/draw.io"),
]
# draw.io adds a PNG copy of every HTML label as a fallback for viewers without
# foreignObject support. Browsers (and GitHub) don't need it, and it is ~95% of the file.
PNG_FALLBACK = re.compile(r'<image [^>]*xlink:href="data:image/png;base64,[^"]*"[^>]*/>')


def find_drawio():
    found = os.environ.get("DRAWIO") or shutil.which("drawio") or shutil.which("draw.io")
    if found:
        return found
    return next((str(p) for p in DRAWIO_EXE if p.is_file()), None)


def export_svgs(sources):
    exe = find_drawio()
    if not exe:
        print("draw.io desktop not found (set DRAWIO=<path>); skipped SVG export")
        return
    svg_dir = HERE / "svg"
    svg_dir.mkdir(exist_ok=True)
    for src in sources:
        out = svg_dir / f"{src.stem}.svg"
        subprocess.run([exe, "--export", "--format", "svg", "--theme", "light",
                        "--embed-svg-fonts", "false", "--output", str(out), str(src)],
                       check=True, capture_output=True)
        svg = PNG_FALLBACK.sub("", out.read_text(encoding="utf-8"))
        # Opaque white page, so black lines and text stay readable in GitHub dark mode.
        svg = re.sub(r"background(-color)?: transparent", r"background\1: #ffffff", svg, count=2)
        out.write_text(svg, encoding="utf-8")
        print("wrote", out.relative_to(REPO))


if __name__ == "__main__":
    main()
