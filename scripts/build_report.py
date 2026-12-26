"""
Build the CIE 478 technical report (docs/project_report.md) into:
  1. build/report/report.html          (print-ready HTML with TOC & embedded equation PNGs)
  2. docs/CIE478_Project_Report.docx   (self-contained ECMA-376 Word document, pure Python)

All 16 display equations (including piecewise cases) are rendered to high-DPI PNGs
with matplotlib mathtext. Inline math converts cleanly into Unicode + subscript /
superscript runs in both HTML and Word.

Usage:  python scripts/build_report.py
"""

from __future__ import annotations

import html
import os
import re
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

ROOT = Path(__file__).resolve().parents[1]
MD_PATH = ROOT / "docs" / "project_report.md"
OUT_DIR = ROOT / "build" / "report"
EQ_DIR = OUT_DIR / "eq"
HTML_PATH = OUT_DIR / "report.html"
DOCX_PATH = ROOT / "docs" / "CIE478_Project_Report.docx"

os.environ.setdefault("MPLCONFIGDIR", str(OUT_DIR / ".mplcache"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

AUTHORS = [
    ("Abdullah Ahmed", "202200206"),
    ("Mohamed Ali", "202200594"),
    ("Ahmed Amgad", "202200393"),
]
PAGE_WIDTH_PX = 640        # usable width at 96 dpi on A4 with 2 cm margins
DOCX_CONTENT_DXA = 9638    # 21.0 cm - 2 * 2.0 cm = 17.0 cm = 9638 dxa
EMU_PER_PX = 9525          # 914400 / 96

# ---------------------------------------------------------------------------
# LaTeX -> HTML / Unicode+sub/sup tokens (inline math)
# ---------------------------------------------------------------------------

SYMBOLS = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε",
    "theta": "θ", "lambda": "λ", "mu": "μ", "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ",
    "phi": "φ", "varphi": "φ", "omega": "ω", "Delta": "Δ", "Lambda": "Λ", "Sigma": "Σ",
    "Phi": "Φ", "Omega": "Ω", "Gamma": "Γ",
    "times": "×", "in": "∈", "pm": "±", "mp": "∓", "rightarrow": "→", "to": "→",
    "leftarrow": "←", "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "approx": "≈", "neq": "≠",
    "ne": "≠", "dots": "…", "ldots": "…", "cdots": "⋯", "cdot": "·", "sum": "Σ", "circ": "°",
    "sim": "~", "cup": "∪", "mid": "|", "implies": "⇒", "Rightarrow": "⇒", "propto": "∝",
    "infty": "∞", "lfloor": "⌊", "rfloor": "⌋", "lceil": "⌈", "rceil": "⌉", "partial": "∂",
    "ln": "ln", "log": "log", "arg": "arg", "min": "min", "max": "max", "exp": "exp",
    "bmod": " mod ", "quad": "\u2003", "qquad": "\u2003\u2003", ",": "\u2009", ";": "\u2002",
    "!": "", " ": " ", "{": "{", "}": "}", "%": "%", "_": "_", "&": "&amp;", "#": "#",
    "|": "‖", "langle": "⟨", "rangle": "⟩", "forall": "∀", "angle": "∠",
}
DROP = {"left", "right", "big", "Big", "bigg", "Bigg", "displaystyle", "limits"}
BLACKBOARD = {"E": "𝔼", "R": "ℝ", "C": "ℂ", "N": "ℕ", "Z": "ℤ"}
CALLIGRAPHIC = {"A": "𝒜", "N": "𝒩", "U": "𝒰", "CN": "𝒞𝒩", "S": "𝒮"}


class _TexParser:
    def __init__(self, src: str) -> None:
        self.s = src
        self.i = 0

    def parse(self, stop: str | None = None) -> str:
        out: list[str] = []
        while self.i < len(self.s):
            c = self.s[self.i]
            if stop is not None and c == stop:
                self.i += 1
                return "".join(out)
            if c == "\\":
                out.append(self._command())
            elif c == "{":
                self.i += 1
                out.append(self.parse("}"))
            elif c in "^_":
                self.i += 1
                arg = self._arg()
                tag = "sup" if c == "^" else "sub"
                out.append(f"<{tag}>{arg}</{tag}>")
            elif c == "&":
                out.append(" ")
                self.i += 1
            elif c == "<":
                out.append("&lt;")
                self.i += 1
            elif c == ">":
                out.append("&gt;")
                self.i += 1
            elif c == "~":
                out.append("\u00a0")
                self.i += 1
            else:
                out.append(c)
                self.i += 1
        return "".join(out)

    def _arg(self) -> str:
        while self.i < len(self.s) and self.s[self.i] == " ":
            self.i += 1
        if self.i >= len(self.s):
            return ""
        c = self.s[self.i]
        if c == "{":
            self.i += 1
            return self.parse("}")
        if c == "\\":
            return self._command()
        self.i += 1
        return html.escape(c)

    def _raw_group(self) -> str:
        while self.i < len(self.s) and self.s[self.i] == " ":
            self.i += 1
        if self.i >= len(self.s) or self.s[self.i] != "{":
            return self._arg()
        depth, start = 0, self.i
        while self.i < len(self.s):
            ch = self.s[self.i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    self.i += 1
                    break
            self.i += 1
        raw = self.s[start + 1 : self.i - 1]
        raw = raw.replace("\\_", "_").replace("\\%", "%").replace("\\&", "&")
        return html.escape(raw)

    def _command(self) -> str:
        self.i += 1
        if self.i >= len(self.s):
            return ""
        c = self.s[self.i]
        if not c.isalpha():
            self.i += 1
            if c == "\\":
                return "; "
            return SYMBOLS.get(c, c)
        m = re.match(r"[A-Za-z]+", self.s[self.i :])
        name = m.group(0)
        self.i += len(name)
        if name in DROP:
            return ""
        if name in ("text", "mathrm", "textrm", "operatorname", "mathit", "textit"):
            return self._raw_group()
        if name in ("mathbf", "textbf", "boldsymbol"):
            return f"<b>{self._arg()}</b>"
        if name == "mathbb":
            a = self._raw_group()
            return BLACKBOARD.get(a, a)
        if name == "mathcal":
            a = self._raw_group()
            return CALLIGRAPHIC.get(a, a)
        if name in ("widehat", "hat"):
            return _hat(self._arg())
        if name in ("bar", "overline"):
            return self._arg() + "\u0304"
        if name in ("frac", "dfrac", "tfrac"):
            num, den = self._arg(), self._arg()
            return f"{_paren(num)}/{_paren(den)}"
        if name == "sqrt":
            return f"√{_paren(self._arg(), force=True)}"
        if name in ("begin", "end"):
            env = self._raw_group()
            return "{ " if (name == "begin" and env == "cases") else (" " if name == "end" else "")
        return SYMBOLS.get(name, name)


def _plain_len(s: str) -> int:
    return len(re.sub(r"<[^>]+>|&[a-z]+;", "x", s))


def _paren(s: str, force: bool = False) -> str:
    bare = re.sub(r"<[^>]+>", "", s)
    if force or (_plain_len(s) > 1 and re.search(r"[\s+\-−·×/=]", bare)):
        return f"({s})"
    return s


def _hat(s: str) -> str:
    m = re.match(r"((?:<[^>]+>)*)(&[a-z]+;|.)", s, flags=re.S)
    if not m:
        return s
    return m.group(1) + m.group(2) + "\u0302" + s[m.end() :]


def tex_to_html(tex: str) -> str:
    return _TexParser(tex.strip()).parse()


# ---------------------------------------------------------------------------
# Display math -> PNG (matplotlib mathtext)
# ---------------------------------------------------------------------------

plt.rcParams["mathtext.fontset"] = "cm"
_eq_counter = [0]
_eq_cache: dict[str, tuple[Path, int, int]] = {}


def _mathtext_prep(tex: str) -> str:
    t = tex
    t = re.sub(r"\\text\{([^{}]*)\}", lambda m: r"\mathrm{" + m.group(1).replace(" ", r"\ ") + "}", t)
    t = re.sub(r"\\le(?![a-zA-Z])", r"\\leq", t)
    t = re.sub(r"\\ge(?![a-zA-Z])", r"\\geq", t)
    t = (
        t.replace(r"\dfrac", r"\frac")
        .replace(r"\bmod", r"\ \mathrm{mod}\ ")
        .replace(r"\implies", r"\Rightarrow")
        .replace(r"\big|", "|")
        .replace(r"\big(", "(")
        .replace(r"\big)", ")")
        .replace(r"\qquad", r"\ \ \ \ ")
        .replace(r"\quad", r"\ \ ")
        .replace(r"\dots", r"\ldots")
        .replace(r"\arg", r"\mathrm{arg}")
        .replace(r"\ln", r"\mathrm{ln}")
        .replace(r"\mid", "|")
        .replace(r"\!", "")
    )
    return t


def _render_cases_png(tex: str, path: Path) -> bool:
    m = re.match(r"^(.*?)\\begin\{cases\}(.*?)\\end\{cases\}(.*)$", tex, flags=re.S)
    if not m:
        return False
    lhs, body, rhs = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
    rows = [r.strip() for r in body.split(r"\\") if r.strip()]
    top_parts = [p.strip() for p in rows[0].split("&", 1)]
    bot_parts = [p.strip() for p in rows[1].split("&", 1)] if len(rows) > 1 else ["0", ""]

    fig = plt.figure(figsize=(8.6, 1.05))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")

    if rhs:
        # Wider layout for LTF dual equation + score_dual on the right
        fig.set_size_inches(10.0, 1.08)
        ax.text(0.02, 0.50, f"${_mathtext_prep(lhs)}$", fontsize=12.5, va="center", ha="left")
        ax.text(0.115, 0.50, r"$\{$", fontsize=34, va="center", ha="left")
        ax.text(0.155, 0.72, f"${_mathtext_prep(top_parts[0].rstrip(','))}$,   ${_mathtext_prep(top_parts[1].rstrip(','))}$,", fontsize=11.5, va="center", ha="left")
        ax.text(0.155, 0.24, f"${_mathtext_prep(bot_parts[0].rstrip(','))}$,   ${_mathtext_prep(bot_parts[1])}$", fontsize=11.5, va="center", ha="left")
        ax.text(0.56, 0.50, f"${_mathtext_prep(rhs)}$", fontsize=12.5, va="center", ha="left")
    else:
        fig.set_size_inches(6.6, 1.05)
        ax.text(0.06, 0.50, f"${_mathtext_prep(lhs)}$", fontsize=13, va="center", ha="left")
        ax.text(0.165, 0.50, r"$\{$", fontsize=34, va="center", ha="left")
        ax.text(0.22, 0.72, f"${_mathtext_prep(top_parts[0].rstrip(','))}$,   ${_mathtext_prep(top_parts[1].rstrip(','))}$,", fontsize=12, va="center", ha="left")
        ax.text(0.22, 0.24, f"${_mathtext_prep(bot_parts[0].rstrip(','))}$,   ${_mathtext_prep(bot_parts[1])}$", fontsize=12, va="center", ha="left")

    fig.savefig(path, dpi=220, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)
    return True


def render_display_math_asset(tex: str) -> tuple[Path | None, int, int]:
    tex = tex.strip()
    if tex in _eq_cache:
        return _eq_cache[tex]
    _eq_counter[0] += 1
    path = EQ_DIR / f"eq{_eq_counter[0]:03d}.png"
    try:
        if r"\begin{cases}" in tex:
            ok = _render_cases_png(tex, path)
            if not ok:
                raise RuntimeError("Invalid cases syntax")
        else:
            fig = plt.figure(figsize=(0.01, 0.01))
            fig.text(0, 0, f"${_mathtext_prep(tex)}$", fontsize=13)
            fig.savefig(path, dpi=220, bbox_inches="tight", pad_inches=0.04, facecolor="white")
            plt.close(fig)
        with Image.open(path) as im:
            w, h = im.size
        disp_w = w * 96.0 / 220.0
        scale = min(1.0, (PAGE_WIDTH_PX - 20) / disp_w)
        dw, dh = int(disp_w * scale), int(h * 96.0 / 220.0 * scale)
        _eq_cache[tex] = (path, dw, dh)
        return _eq_cache[tex]
    except Exception as exc:
        plt.close("all")
        print(f"WARNING: display equation fallback for eq{_eq_counter[0]:03d}: {exc}")
        return None, 0, 0


def render_display_math_html(tex: str) -> str:
    path, dw, dh = render_display_math_asset(tex)
    if path is not None:
        return f"<p class=eq align=center><img src=\"{path.as_uri()}\" width={dw} height={dh} alt=\"equation\"></p>"
    return f"<p class=eqtext align=center>{tex_to_html(tex)}</p>"


# ---------------------------------------------------------------------------
# Inline Markdown -> HTML + DOCX Run Tokens
# ---------------------------------------------------------------------------


def inline_html(text: str) -> str:
    holders: list[str] = []

    def _hold(s: str) -> str:
        holders.append(s)
        return f"\x00{len(holders) - 1}\x00"

    text = re.sub(r"`([^`]+)`", lambda m: _hold(f"<code>{html.escape(m.group(1))}</code>"), text)
    text = re.sub(r"(?<!\$)\$(?!\$)(.+?)(?<!\\)\$", lambda m: _hold(f"<span class=m>{tex_to_html(m.group(1))}</span>"), text)
    text = html.escape(text, quote=False).replace("\\|", "|")
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", lambda m: f"<a href=\"{m.group(2)}\">{m.group(1)}</a>" if m.group(2).startswith("http") else m.group(1), text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", text)
    for _ in range(3):
        text = re.sub(r"\x00(\d+)\x00", lambda m: holders[int(m.group(1))], text)
    return text


def _clean_xml(s: str) -> str:
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", s)


def _html_math_to_docx_runs(math_html: str, *, bold: bool = False, font_pt: float | None = None, color: str | None = None) -> str:
    """Convert tex_to_html() output (with <sub>/<sup>/<b>/&lt;/&gt;/&amp;) into OOXML <w:r> elements."""
    out: list[str] = []
    tokens = re.split(r"(<(?:sub|sup|b)>|</(?:sub|sup|b)>)", math_html)
    sub_d, sup_d, b_d = 0, 0, 0
    for tok in tokens:
        if tok == "<sub>":
            sub_d += 1
        elif tok == "</sub>":
            sub_d = max(0, sub_d - 1)
        elif tok == "<sup>":
            sup_d += 1
        elif tok == "</sup>":
            sup_d = max(0, sup_d - 1)
        elif tok == "<b>":
            b_d += 1
        elif tok == "</b>":
            b_d = max(0, b_d - 1)
        elif tok:
            plain = _clean_xml(html.unescape(re.sub(r"<[^>]+>", "", tok)))
            if not plain:
                continue
            rpr = ['<w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/>', "<w:i/>"]
            if bold or b_d > 0:
                rpr.append("<w:b/>")
            if color:
                rpr.append(f'<w:color w:val="{color}"/>')
            if font_pt is not None:
                hp = int(round(font_pt * 2))
                rpr.append(f'<w:sz w:val="{hp}"/><w:szCs w:val="{hp}"/>')
            if sup_d > 0:
                rpr.append('<w:vertAlign w:val="superscript"/>')
            elif sub_d > 0:
                rpr.append('<w:vertAlign w:val="subscript"/>')
            out.append(f'<w:r><w:rPr>{"".join(rpr)}</w:rPr><w:t xml:space="preserve">{xml_escape(plain)}</w:t></w:r>')
    return "".join(out)


def _docx_text_run(text: str, *, bold: bool = False, italic: bool = False, code: bool = False, font_pt: float | None = None, color: str | None = None) -> str:
    clean = _clean_xml(text)
    if not clean:
        return ""
    rpr: list[str] = []
    if code:
        rpr.append('<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/>')
        rpr.append('<w:color w:val="7A1F1F"/>')
        if font_pt is not None:
            hp = int(round(max(font_pt - 1.0, 7.0) * 2))
            rpr.append(f'<w:sz w:val="{hp}"/><w:szCs w:val="{hp}"/>')
    else:
        if color:
            rpr.append(f'<w:color w:val="{color}"/>')
        if font_pt is not None:
            hp = int(round(font_pt * 2))
            rpr.append(f'<w:sz w:val="{hp}"/><w:szCs w:val="{hp}"/>')
    if bold:
        rpr.append("<w:b/>")
    if italic:
        rpr.append("<w:i/>")
    rpr_xml = f"<w:rPr>{''.join(rpr)}</w:rPr>" if rpr else ""
    return f'<w:r>{rpr_xml}<w:t xml:space="preserve">{xml_escape(clean)}</w:t></w:r>'


INLINE_TOKEN_RE = re.compile(
    r"`([^`]+)`"
    r"|(?<!\$)\$(?!\$)(.+?)(?<!\\)\$"
    r"|\[([^\]]+)\]\(([^)]+)\)"
    r"|\*\*(.+?)\*\*"
    r"|(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])"
)


def inline_docx_runs(text: str, *, bold: bool = False, italic: bool = False, font_pt: float | None = None, color: str | None = None) -> str:
    text = text.replace("\\|", "|")
    out: list[str] = []
    pos = 0
    for m in INLINE_TOKEN_RE.finditer(text):
        if m.start() > pos:
            out.append(_docx_text_run(text[pos : m.start()], bold=bold, italic=italic, font_pt=font_pt, color=color))
        if m.group(1) is not None:  # `code`
            out.append(_docx_text_run(m.group(1), bold=bold, code=True, font_pt=font_pt))
        elif m.group(2) is not None:  # $math$
            out.append(_html_math_to_docx_runs(tex_to_html(m.group(2)), bold=bold, font_pt=font_pt, color=color))
        elif m.group(3) is not None:  # [label](url)
            out.append(inline_docx_runs(m.group(3), bold=bold, italic=italic, font_pt=font_pt, color=color))
        elif m.group(5) is not None:  # **bold**
            out.append(inline_docx_runs(m.group(5), bold=True, italic=italic, font_pt=font_pt, color=color))
        elif m.group(6) is not None:  # *italic*
            out.append(inline_docx_runs(m.group(6), bold=bold, italic=True, font_pt=font_pt, color=color))
        pos = m.end()
    if pos < len(text):
        out.append(_docx_text_run(text[pos:], bold=bold, italic=italic, font_pt=font_pt, color=color))
    return "".join(out)


# ---------------------------------------------------------------------------
# AST Parsing of Markdown + Shared Heading Extraction for TOC
# ---------------------------------------------------------------------------

LIST_RE = re.compile(r"^(\s*)([-*]|\d+\.)\s+(.*)$")


def split_row(line: str) -> list[str]:
    cells, cur, in_code, in_math, i = [], [], False, False, 0
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    while i < len(s):
        ch = s[i]
        if ch == "\\" and i + 1 < len(s) and s[i + 1] == "|":
            cur.append("\\|")
            i += 2
            continue
        if ch == "`":
            in_code = not in_code
        elif ch == "$" and not in_code:
            in_math = not in_math
        if ch == "|" and not in_code and not in_math:
            cells.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
        i += 1
    cells.append("".join(cur).strip())
    return cells


def parse_markdown_blocks(md: str) -> tuple[list[tuple[int, str, str]], list[tuple]]:
    """
    Parse docs/project_report.md after top preamble into structured blocks and a heading list.
    Heading tuple: (level, text, anchor_id) where level=1 corresponds to `## `.
    """
    lines = md.splitlines()
    for start_idx, ln in enumerate(lines):
        if re.match(r"^##\s+", ln.strip()):
            lines = lines[start_idx:]
            break

    blocks: list[tuple] = []
    headings: list[tuple[int, str, str]] = []
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        s = line.strip()
        if not s or s == "---":
            i += 1
            continue
        if s.startswith("```"):
            i += 1
            code: list[str] = []
            while i < n and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            i += 1
            blocks.append(("code", "\n".join(code)))
            continue
        hm = re.match(r"^(#{1,6})\s+(.*)$", s)
        if hm:
            raw_lvl = len(hm.group(1))
            if raw_lvl == 1:
                i += 1
                continue
            lvl = min(raw_lvl - 1, 4)  # ## -> 1, ### -> 2, #### -> 3
            htext = hm.group(2).strip()
            anchor = f"sec-{len(headings) + 1}"
            headings.append((lvl, htext, anchor))
            blocks.append(("heading", lvl, htext, anchor))
            i += 1
            continue
        if s.startswith("!["):
            m = re.match(r"!\[(.*?)\]\((.*?)\)", s)
            if m:
                blocks.append(("image", m.group(1), m.group(2)))
            i += 1
            continue
        if s.startswith("$$") and s.endswith("$$") and len(s) > 4:
            blocks.append(("math", s[2:-2]))
            i += 1
            continue
        if s.startswith("|"):
            rows: list[str] = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(lines[i])
                i += 1
            blocks.append(("table", rows))
            continue
        if s.startswith(">"):
            quote: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                quote.append(lines[i].strip().lstrip(">").strip())
                i += 1
            blocks.append(("quote", " ".join(q for q in quote if not q.startswith("[!"))))
            continue
        if LIST_RE.match(line):
            items: list[tuple[int, bool, int, list[str]]] = []
            while i < n:
                cur = lines[i]
                lm = LIST_RE.match(cur)
                if lm:
                    marker = lm.group(2)
                    ordered = marker[0].isdigit()
                    num = int(marker[:-1]) if ordered else 0
                    items.append((len(lm.group(1).expandtabs(4)), ordered, num, [lm.group(3)]))
                    i += 1
                elif cur.strip() and (cur.startswith("  ") or cur.startswith("\t")) and items:
                    items[-1][3].append(cur)
                    i += 1
                else:
                    break
            blocks.append(("list", items))
            continue
        para: list[str] = []
        while i < n:
            t = lines[i].strip()
            if not t or t == "---" or t.startswith(("#", "|", "```", "![", "$$", ">")) or LIST_RE.match(lines[i]):
                break
            para.append(t)
            i += 1
        blocks.append(("para", " ".join(para), bool(para and para[0].startswith("*Figure"))))
    return headings, blocks


# ---------------------------------------------------------------------------
# HTML Rendering (build/report/report.html)
# ---------------------------------------------------------------------------


def _render_html_table(rows: list[str]) -> str:
    header = split_row(rows[0])
    aligns = [
        "right" if sp.endswith(":") and not sp.startswith(":") else ("center" if sp.startswith(":") and sp.endswith(":") else "left")
        for sp in (c.strip() for c in split_row(rows[1]))
    ]
    out = ["<table class=grid cellspacing=0 cellpadding=3>", "<thead><tr>"]
    for idx, cell in enumerate(header):
        out.append(f"<th align={aligns[idx] if idx < len(aligns) else 'left'}>{inline_html(cell)}</th>")
    out.append("</tr></thead><tbody>")
    for r in rows[2:]:
        cells = split_row(r)
        out.append("<tr>")
        for idx, cell in enumerate(cells):
            al = aligns[idx] if idx < len(aligns) else "left"
            out.append(f"<td align={al}>{inline_html(cell)}</td>")
        out.append("</tr>")
    out.append("</tbody></table><p class=after-table>&nbsp;</p>")
    return "\n".join(out)


def _render_html_list(items: list[tuple[int, bool, int, list[str]]]) -> str:
    out: list[str] = []
    stack: list[tuple[int, str]] = []
    for indent, ordered, num, body in items:
        tag = "ol" if ordered else "ul"
        while stack and indent < stack[-1][0]:
            out.append(f"</li></{stack.pop()[1]}>")
        if stack and indent == stack[-1][0] and tag != stack[-1][1]:
            out.append(f"</li></{stack.pop()[1]}>")
        if not stack or indent > stack[-1][0]:
            start = f" start={num}" if ordered else ""
            out.append(f"<{tag}{start}>")
            stack.append((indent, tag))
        else:
            out.append("</li>")
        parts, buf = [], []
        for ln in body:
            st = ln.strip()
            if st.startswith("$$") and st.endswith("$$") and len(st) > 4:
                if buf:
                    parts.append(inline_html(" ".join(buf)))
                    buf = []
                parts.append(render_display_math_html(st[2:-2]))
            else:
                buf.append(st)
        if buf:
            parts.append(inline_html(" ".join(buf)))
        out.append(f"<li>{''.join(parts)}")
    while stack:
        out.append(f"</li></{stack.pop()[1]}>")
    return "\n".join(out)


def _render_html_image(alt: str, src: str) -> str:
    img_path = (MD_PATH.parent / src).resolve()
    with Image.open(img_path) as im:
        w, h = im.size
    dw = PAGE_WIDTH_PX
    dh = int(h * dw / w)
    cap = html.escape(alt)
    cm = re.match(r"(Figure [^:]+:)(.*)", cap)
    if cm:
        cap = f"<b>{cm.group(1)}</b>{cm.group(2)}"
    return (
        f"<p class=fig align=center><img src=\"{img_path.as_uri()}\" width={dw} height={dh} alt=\"{html.escape(alt)}\"></p>\n"
        f"<p class=caption align=center>{cap}</p>"
    )


def render_html_document(headings: list[tuple[int, str, str]], blocks: list[tuple]) -> str:
    toc_lines = ["<div class=toc>"]
    for lvl, htext, anchor in headings:
        if lvl > 2:
            continue
        cls = "toc-1" if lvl == 1 else "toc-2"
        toc_lines.append(f"<p class={cls}><a href=\"#{anchor}\">{inline_html(htext)}</a></p>")
    toc_lines.append("</div>")
    toc_html = "\n".join(toc_lines)

    body_parts: list[str] = []
    for blk in blocks:
        kind = blk[0]
        if kind == "heading":
            _, lvl, htext, anchor = blk
            body_parts.append(f"<h{lvl} id=\"{anchor}\">{inline_html(htext)}</h{lvl}>")
        elif kind == "code":
            body_parts.append("<pre>" + html.escape(blk[1]) + "</pre>")
        elif kind == "image":
            body_parts.append(_render_html_image(blk[1], blk[2]))
        elif kind == "math":
            body_parts.append(render_display_math_html(blk[1]))
        elif kind == "table":
            body_parts.append(_render_html_table(blk[1]))
        elif kind == "quote":
            body_parts.append(f"<p class=note>{inline_html(blk[1])}</p>")
        elif kind == "list":
            body_parts.append(_render_html_list(blk[1]))
        elif kind == "para":
            cls = " class=expl" if blk[2] else ""
            body_parts.append(f"<p{cls}>{inline_html(blk[1])}</p>")

    rows = "\n".join(
        f"<tr><td style='padding:4pt 18pt;font-size:13pt'>{name}</td>"
        f"<td style='padding:4pt 18pt;font-size:13pt;font-family:Consolas'>{sid}</td></tr>"
        for name, sid in AUTHORS
    )
    cover = f"""
<p class=title align=center style='margin-top:70pt;font-size:13pt;color:#444'>Advanced Wireless Communication Systems</p>
<p class=title align=center style='font-size:15pt;font-weight:bold;color:#1F3864'>CIE 478 &mdash; Fall 2026</p>
<p class=title align=center style='margin-top:48pt;font-family:Cambria;font-size:26pt;font-weight:bold;color:#1F3864'>Synchronized IEEE 802.11a<br>OFDM Baseband Receiver</p>
<p class=title align=center style='margin-top:10pt;font-family:Cambria;font-size:15pt;color:#2E5597'>Algorithms, Verification, and Fixed-Point Implementation</p>
<p class=title align=center style='margin-top:6pt;font-size:12pt;color:#444'>Technical Report</p>
<p class=title align=center style='margin-top:56pt;font-size:12pt;font-weight:bold;color:#1F3864'>Submitted by</p>
<table align=center cellspacing=0 cellpadding=0 style='margin-left:auto;margin-right:auto;border-collapse:collapse'>
<tr><th style='padding:4pt 18pt;border-bottom:1pt solid #1F3864;font-size:12pt'>Name</th><th style='padding:4pt 18pt;border-bottom:1pt solid #1F3864;font-size:12pt'>Student ID</th></tr>
{rows}
</table>
<p class=title align=center style='margin-top:60pt;font-size:11pt;color:#444'>Reference standard: IEEE Std 802.11a-1999 (Clause 17 and Annex G)</p>
<p class=title align=center style='font-size:11pt;color:#444'>December 2026</p>
<p class=toc-title>Table of Contents</p>
{toc_html}
"""
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<title>CIE 478 Technical Report - Synchronized IEEE 802.11a OFDM Receiver</title>"
        f"<style>{CSS}</style></head><body>{cover}\n" + "\n".join(body_parts) + "</body></html>"
    )


CSS = """
@page { size: A4 portrait; margin: 2cm 2cm 2cm 2cm; }
body { font-family: Calibri, 'Segoe UI', sans-serif; font-size: 10.5pt; line-height: 1.28; color: #111; }
h1 { font-family: Cambria, Georgia, serif; font-size: 17pt; color: #1F3864; break-before: page; page-break-before: always;
     border-bottom: 1.5pt solid #1F3864; padding-bottom: 2pt; margin-top: 0; break-after: avoid; }
h2 { font-family: Cambria, Georgia, serif; font-size: 13pt; color: #2E5597; margin-top: 14pt; break-after: avoid; }
h3 { font-family: Cambria, Georgia, serif; font-size: 11.5pt; color: #2E5597; margin-top: 10pt; break-after: avoid; }
h4 { font-size: 10.5pt; color: #333; break-after: avoid; }
p { margin: 4pt 0; text-align: justify; }
li { margin: 2pt 0; text-align: justify; }
code { font-family: Consolas, 'Courier New', monospace; font-size: 9pt; color: #7A1F1F; }
pre { font-family: Consolas, 'Courier New', monospace; font-size: 8pt; background: #F3F3F3;
      border: 0.75pt solid #BBBBBB; padding: 6pt; line-height: 1.15; break-inside: avoid; }
span.m { font-family: 'Cambria Math', Cambria, serif; font-style: italic; }
table.grid { border-collapse: collapse; width: 100%; font-size: 8pt; margin: 6pt 0 2pt 0; }
table.grid thead { display: table-header-group; }
table.grid tr { break-inside: avoid; page-break-inside: avoid; }
table.grid th { background: #D9E2F3; border: 0.75pt solid #8EA9DB; font-weight: bold; padding: 2.5pt 3.5pt; }
table.grid td { border: 0.75pt solid #B4C6E7; padding: 2.5pt 3.5pt; vertical-align: top; }
table.grid code { font-size: 7.5pt; }
p.after-table { font-size: 4pt; margin: 0; }
p.fig { margin: 8pt 0 2pt 0; text-align: center; break-inside: avoid; break-after: avoid; }
p.caption { font-size: 9pt; color: #1F3864; text-align: center; margin: 0 0 4pt 0; }
p.expl { font-size: 9.5pt; color: #333; }
p.eq, p.eqtext { text-align: center; margin: 6pt 0; break-inside: avoid; }
p.toc-title { page-break-before: always; break-before: page; font-family: Cambria, Georgia, serif; font-size: 17pt;
              font-weight: bold; color: #1F3864; border-bottom: 1.5pt solid #1F3864; padding-bottom: 2pt; margin-bottom: 10pt; text-align: left; }
div.toc p { margin: 2pt 0; text-align: left; }
div.toc p.toc-1 { font-weight: bold; margin-top: 5pt; font-size: 10.5pt; }
div.toc p.toc-2 { padding-left: 16pt; font-size: 9.8pt; color: #2E5597; }
div.toc a { color: inherit; text-decoration: none; }
p.note { border-left: 3pt solid #2E5597; padding-left: 6pt; color: #333; }
.title { text-align: center; }
"""


# ---------------------------------------------------------------------------
# Pure-Python ECMA-376 OOXML DOCX Generator
# ---------------------------------------------------------------------------

NS_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
NS_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
NS_WP = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
NS_A = "http://schemas.openxmlformats.org/drawingml/2006/main"
NS_PIC = "http://schemas.openxmlformats.org/drawingml/2006/picture"


class _DocxBuilder:
    def __init__(self) -> None:
        self.media: dict[str, tuple[str, bytes, int, int]] = {}  # key -> (rId, png_bytes, px_w, px_h)
        self._pic_id = 0
        self.body: list[str] = []

    def add_image(self, path: Path, max_width_px: int = PAGE_WIDTH_PX) -> tuple[str, int, int, int]:
        key = str(path.resolve())
        if key not in self.media:
            rid = f"rIdImg{len(self.media) + 1}"
            data = path.read_bytes()
            with Image.open(path) as im:
                w, h = im.size
            self.media[key] = (rid, data, w, h)
        rid, _, w, h = self.media[key]
        self._pic_id += 1
        disp_w = min(max_width_px, w)
        if w > max_width_px or max_width_px == PAGE_WIDTH_PX:
            disp_w = max_width_px
        disp_h = int(round(h * disp_w / w))
        return rid, disp_w * EMU_PER_PX, disp_h * EMU_PER_PX, self._pic_id

    def add_eq_image(self, path: Path, dw_px: int, dh_px: int) -> tuple[str, int, int, int]:
        key = str(path.resolve())
        if key not in self.media:
            rid = f"rIdImg{len(self.media) + 1}"
            data = path.read_bytes()
            with Image.open(path) as im:
                w, h = im.size
            self.media[key] = (rid, data, w, h)
        rid, _, _, _ = self.media[key]
        self._pic_id += 1
        return rid, dw_px * EMU_PER_PX, dh_px * EMU_PER_PX, self._pic_id

    def inline_pic_run(self, rid: str, cx: int, cy: int, doc_id: int, name: str = "Image") -> str:
        nm = xml_escape(name)
        return (
            "<w:r><w:drawing>"
            '<wp:inline distT="0" distB="0" distL="0" distR="0">'
            f'<wp:extent cx="{cx}" cy="{cy}"/>'
            '<wp:effectExtent l="0" t="0" r="0" b="0"/>'
            f'<wp:docPr id="{doc_id}" name="{nm}"/>'
            '<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
            '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:nvPicPr><pic:cNvPr id="{doc_id}" name="{nm}"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
            "</pic:pic></a:graphicData></a:graphic>"
            "</wp:inline></w:drawing></w:r>"
        )

    def p(self, runs: str, *, style: str | None = None, align: str | None = None,
          before: int | None = None, after: int | None = None, keep_next: bool = False,
          page_break_before: bool = False, ind_left: int | None = None, hanging: int | None = None,
          shade: str | None = None, border_hex: str | None = None, border_bottom: str | None = None,
          line: int | None = None) -> str:
        ppr: list[str] = []
        if style:
            ppr.append(f'<w:pStyle w:val="{style}"/>')
        if keep_next:
            ppr.append("<w:keepNext/>")
        if page_break_before:
            ppr.append("<w:pageBreakBefore/>")
        if shade or border_hex or border_bottom:
            if border_hex:
                pb = (
                    f'<w:pBdr><w:top w:val="single" w:sz="6" w:space="4" w:color="{border_hex}"/>'
                    f'<w:left w:val="single" w:sz="6" w:space="4" w:color="{border_hex}"/>'
                    f'<w:bottom w:val="single" w:sz="6" w:space="4" w:color="{border_hex}"/>'
                    f'<w:right w:val="single" w:sz="6" w:space="4" w:color="{border_hex}"/></w:pBdr>'
                )
                ppr.append(pb)
            elif border_bottom:
                ppr.append(f'<w:pBdr><w:bottom w:val="single" w:sz="12" w:space="2" w:color="{border_bottom}"/></w:pBdr>')
            if shade:
                ppr.append(f'<w:shd w:val="clear" w:color="auto" w:fill="{shade}"/>')
        sp: list[str] = []
        if before is not None:
            sp.append(f'w:before="{before}"')
        if after is not None:
            sp.append(f'w:after="{after}"')
        if line is not None:
            sp.append(f'w:line="{line}" w:lineRule="auto"')
        if sp:
            ppr.append(f'<w:spacing {" ".join(sp)}/>')
        if ind_left is not None or hanging is not None:
            ind_a = []
            if ind_left is not None:
                ind_a.append(f'w:left="{ind_left}"')
            if hanging is not None:
                ind_a.append(f'w:hanging="{hanging}"')
            ppr.append(f'<w:ind {" ".join(ind_a)}/>')
        if align:
            ppr.append(f'<w:jc w:val="{align}"/>')
        ppr_xml = f"<w:pPr>{''.join(ppr)}</w:pPr>" if ppr else ""
        return f"<w:p>{ppr_xml}{runs}</w:p>"

    def add_cover_and_toc(self, headings: list[tuple[int, str, str]]) -> None:
        self.body.append(self.p(_docx_text_run("Advanced Wireless Communication Systems", font_pt=13, color="444444"), align="center", before=1200, after=80))
        self.body.append(self.p(_docx_text_run("CIE 478 — Fall 2026", bold=True, font_pt=15, color="1F3864"), align="center", before=0, after=400))
        self.body.append(self.p(_docx_text_run("Synchronized IEEE 802.11a", bold=True, font_pt=26, color="1F3864"), align="center", before=500, after=60))
        self.body.append(self.p(_docx_text_run("OFDM Baseband Receiver", bold=True, font_pt=26, color="1F3864"), align="center", before=0, after=180))
        self.body.append(self.p(_docx_text_run("Algorithms, Verification, and Fixed-Point Implementation", font_pt=15, color="2E5597"), align="center", before=0, after=100))
        self.body.append(self.p(_docx_text_run("Technical Report", font_pt=12, color="444444"), align="center", before=0, after=800))
        self.body.append(self.p(_docx_text_run("Submitted by", bold=True, font_pt=12, color="1F3864"), align="center", before=200, after=140))

        # Centered 2-column authors table
        col_w = [3400, 2200]
        rows_xml = [
            '<w:tr>'
            f'<w:tc><w:tcPr><w:tcW w:w="{col_w[0]}" w:type="dxa"/><w:tcBorders><w:bottom w:val="single" w:sz="8" w:color="1F3864"/></w:tcBorders></w:tcPr>'
            + self.p(_docx_text_run("Name", bold=True, font_pt=12, color="1F3864"), align="center", before=40, after=60)
            + "</w:tc>"
            f'<w:tc><w:tcPr><w:tcW w:w="{col_w[1]}" w:type="dxa"/><w:tcBorders><w:bottom w:val="single" w:sz="8" w:color="1F3864"/></w:tcBorders></w:tcPr>'
            + self.p(_docx_text_run("Student ID", bold=True, font_pt=12, color="1F3864"), align="center", before=40, after=60)
            + "</w:tc></w:tr>"
        ]
        for name, sid in AUTHORS:
            rows_xml.append(
                "<w:tr>"
                f'<w:tc><w:tcPr><w:tcW w:w="{col_w[0]}" w:type="dxa"/></w:tcPr>'
                + self.p(_docx_text_run(name, font_pt=13), align="center", before=60, after=60)
                + "</w:tc>"
                f'<w:tc><w:tcPr><w:tcW w:w="{col_w[1]}" w:type="dxa"/></w:tcPr>'
                + self.p(_docx_text_run(sid, code=True, font_pt=13).replace('color w:val="7A1F1F"', 'color w:val="111111"'), align="center", before=60, after=60)
                + "</w:tc></w:tr>"
            )
        self.body.append(
            "<w:tbl><w:tblPr><w:jc w:val=\"center\"/><w:tblW w:w=\"5600\" w:type=\"dxa\"/>"
            '<w:tblBorders><w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/><w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/></w:tblBorders>'
            f'</w:tblPr><w:tblGrid><w:gridCol w:w="{col_w[0]}"/><w:gridCol w:w="{col_w[1]}"/></w:tblGrid>'
            + "".join(rows_xml)
            + "</w:tbl>"
        )
        self.body.append(self.p(_docx_text_run("Reference standard: IEEE Std 802.11a-1999 (Clause 17 and Annex G)", font_pt=11, color="444444"), align="center", before=900, after=60))
        self.body.append(self.p(_docx_text_run("December 2026", font_pt=11, color="444444"), align="center", before=0, after=0))

        # Page break -> Table of Contents page
        self.body.append(self.p(_docx_text_run("Table of Contents", bold=True, font_pt=17, color="1F3864"), page_break_before=True, border_bottom="1F3864", before=0, after=160))

        # Native Word TOC field with pre-populated clean heading index inside separate..end
        self.body.append(self.p('<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText xml:space="preserve"> TOC \\o "1-2" \\h \\z \\u </w:instrText></w:r><w:r><w:fldChar w:fldCharType="separate"/></w:r>', after=0))
        for lvl, htext, _ in headings:
            if lvl > 2:
                continue
            if lvl == 1:
                self.body.append(self.p(inline_docx_runs(htext, bold=True, font_pt=10.5, color="1F3864"), before=80, after=30))
            else:
                self.body.append(self.p(inline_docx_runs(htext, font_pt=9.8, color="2E5597"), ind_left=360, before=20, after=20))
        self.body.append(self.p('<w:r><w:fldChar w:fldCharType="end"/></w:r>', after=80))

    def add_table(self, rows: list[str]) -> None:
        header = split_row(rows[0])
        aligns = [
            "right" if sp.endswith(":") and not sp.startswith(":") else ("center" if sp.startswith(":") and sp.endswith(":") else "left")
            for sp in (c.strip() for c in split_row(rows[1]))
        ]
        n_cols = len(header)
        data_rows = [split_row(r) for r in rows[2:]]

        # Compute balanced proportional widths from longest non-tag text in each column
        max_lens = [max(len(re.sub(r"`|\$|\\", "", header[c])), 4) for c in range(n_cols)]
        for r in data_rows:
            for c in range(min(n_cols, len(r))):
                max_lens[c] = max(max_lens[c], min(42, len(re.sub(r"`|\$|\\", "", r[c]))))
        weights = [max(6, ml ** 0.78) for ml in max_lens]
        total_w = sum(weights)
        col_widths = [max(650, int(round(DOCX_CONTENT_DXA * w / total_w))) for w in weights]
        col_widths[-1] += DOCX_CONTENT_DXA - sum(col_widths)

        font_pt = 8.5 if n_cols <= 4 else 7.8
        grid_xml = "".join(f'<w:gridCol w:w="{cw}"/>' for cw in col_widths)
        trs: list[str] = []

        # Header row
        htcs = []
        for idx, cell in enumerate(header):
            al = aligns[idx] if idx < len(aligns) else "left"
            htcs.append(
                f'<w:tc><w:tcPr><w:tcW w:w="{col_widths[idx]}" w:type="dxa"/><w:shd w:val="clear" w:color="auto" w:fill="D9E2F3"/></w:tcPr>'
                + self.p(inline_docx_runs(cell, bold=True, font_pt=font_pt), align=al, before=30, after=30)
                + "</w:tc>"
            )
        trs.append("<w:tr><w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>" + "".join(htcs) + "</w:tr>")

        # Body rows
        for r_idx, cells in enumerate(data_rows):
            bg = ' w:fill="F9FBFE"' if (r_idx % 2 == 1) else ""
            shd = f'<w:shd w:val="clear" w:color="auto"{bg}/>' if bg else ""
            tcs = []
            for idx in range(n_cols):
                cell = cells[idx] if idx < len(cells) else ""
                al = aligns[idx] if idx < len(aligns) else "left"
                tcs.append(
                    f'<w:tc><w:tcPr><w:tcW w:w="{col_widths[idx]}" w:type="dxa"/>{shd}</w:tcPr>'
                    + self.p(inline_docx_runs(cell, font_pt=font_pt), align=al, before=24, after=24)
                    + "</w:tc>"
                )
            trs.append("<w:tr><w:trPr><w:cantSplit/></w:trPr>" + "".join(tcs) + "</w:tr>")

        borders = (
            '<w:tblBorders>'
            '<w:top w:val="single" w:sz="6" w:color="8EA9DB"/>'
            '<w:left w:val="single" w:sz="6" w:color="8EA9DB"/>'
            '<w:bottom w:val="single" w:sz="6" w:color="8EA9DB"/>'
            '<w:right w:val="single" w:sz="6" w:color="8EA9DB"/>'
            '<w:insideH w:val="single" w:sz="4" w:color="B4C6E7"/>'
            '<w:insideV w:val="single" w:sz="4" w:color="B4C6E7"/>'
            "</w:tblBorders>"
        )
        margins = '<w:tblCellMar><w:top w:w="30" w:type="dxa"/><w:left w:w="60" w:type="dxa"/><w:bottom w:w="30" w:type="dxa"/><w:right w:w="60" w:type="dxa"/></w:tblCellMar>'
        self.body.append(
            f'<w:tbl><w:tblPr><w:tblW w:w="{DOCX_CONTENT_DXA}" w:type="dxa"/><w:tblLayout w:type="fixed"/>{borders}{margins}</w:tblPr>'
            f"<w:tblGrid>{grid_xml}</w:tblGrid>{''.join(trs)}</w:tbl>"
        )
        self.body.append(self.p("", before=0, after=60))

    def add_list(self, items: list[tuple[int, bool, int, list[str]]]) -> None:
        counters: dict[int, int] = {}
        for indent, ordered, num, body in items:
            level = min(3, indent // 2)
            for k in list(counters):
                if k > level:
                    del counters[k]
            if ordered:
                counters[level] = counters.get(level, num - 1) + 1
                prefix = f"{counters[level]}. "
            else:
                prefix = "• "
            left_dxa = 420 + level * 320
            text_lines: list[str] = []
            for ln in body:
                st = ln.strip()
                if st.startswith("$$") and st.endswith("$$") and len(st) > 4:
                    if text_lines:
                        self.body.append(self.p(inline_docx_runs(prefix + " ".join(text_lines), font_pt=10.5), align="both", ind_left=left_dxa, hanging=240, before=20, after=30))
                        text_lines = []
                        prefix = ""
                    self.add_math_block(st[2:-2])
                else:
                    text_lines.append(st)
            if text_lines:
                self.body.append(self.p(inline_docx_runs(prefix + " ".join(text_lines), font_pt=10.5), align="both", ind_left=left_dxa, hanging=240, before=20, after=30))

    def add_math_block(self, tex: str) -> None:
        path, dw, dh = render_display_math_asset(tex)
        if path is not None:
            rid, cx, cy, doc_id = self.add_eq_image(path, dw, dh)
            self.body.append(self.p(self.inline_pic_run(rid, cx, cy, doc_id, name=f"eq_{doc_id}"), align="center", before=60, after=60))
        else:
            self.body.append(self.p(inline_docx_runs(f"${tex}$", font_pt=11), align="center", before=60, after=60))

    def add_figure(self, alt: str, src: str) -> None:
        img_path = (MD_PATH.parent / src).resolve()
        rid, cx, cy, doc_id = self.add_image(img_path, max_width_px=PAGE_WIDTH_PX)
        self.body.append(self.p(self.inline_pic_run(rid, cx, cy, doc_id, name=img_path.name), align="center", keep_next=True, before=100, after=40))
        cm = re.match(r"^(Figure [^:]+:)(.*)$", alt.strip())
        if cm:
            cap_runs = _docx_text_run(cm.group(1), bold=True, font_pt=9.0, color="1F3864") + inline_docx_runs(cm.group(2), font_pt=9.0, color="1F3864")
        else:
            cap_runs = inline_docx_runs(alt, font_pt=9.0, color="1F3864")
        self.body.append(self.p(cap_runs, align="center", before=0, after=80))

    def build_blocks(self, headings: list[tuple[int, str, str]], blocks: list[tuple]) -> None:
        self.add_cover_and_toc(headings)
        for blk in blocks:
            kind = blk[0]
            if kind == "heading":
                _, lvl, htext, _ = blk
                if lvl == 1:
                    self.body.append(self.p(inline_docx_runs(htext, bold=True, font_pt=16, color="1F3864"), style="Heading1", keep_next=True, page_break_before=True, border_bottom="1F3864", before=0, after=120))
                elif lvl == 2:
                    self.body.append(self.p(inline_docx_runs(htext, bold=True, font_pt=13, color="2E5597"), style="Heading2", keep_next=True, before=180, after=60))
                elif lvl == 3:
                    self.body.append(self.p(inline_docx_runs(htext, bold=True, font_pt=11.5, color="2E5597"), style="Heading3", keep_next=True, before=120, after=40))
                else:
                    self.body.append(self.p(inline_docx_runs(htext, bold=True, font_pt=10.5, color="333333"), style="Heading4", keep_next=True, before=80, after=30))
            elif kind == "code":
                lines = _clean_xml(blk[1]).split("\n")
                runs = "<w:br/>".join(_docx_text_run(ln, code=True, font_pt=8.2).replace('color w:val="7A1F1F"', 'color w:val="111111"') for ln in lines)
                self.body.append(self.p(runs, shade="F3F3F3", border_hex="BBBBBB", before=60, after=80, line=260))
            elif kind == "image":
                self.add_figure(blk[1], blk[2])
            elif kind == "math":
                self.add_math_block(blk[1])
            elif kind == "table":
                self.add_table(blk[1])
            elif kind == "quote":
                self.body.append(self.p(inline_docx_runs(blk[1], font_pt=10, color="333333"), ind_left=240, before=60, after=60))
            elif kind == "list":
                self.add_list(blk[1])
            elif kind == "para":
                _, text, is_expl = blk
                pt = 9.5 if is_expl else 10.5
                col = "333333" if is_expl else None
                self.body.append(self.p(inline_docx_runs(text, font_pt=pt, color=col), align="both", before=40, after=60, line=276))

    def save(self, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        content_types = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
            '<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>'
            '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
            '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>'
            "</Types>"
        )
        root_rels = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>'
            '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>'
            "</Relationships>"
        )
        core_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
            'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
            "<dc:title>CIE 478 Technical Report: Synchronized IEEE 802.11a OFDM Receiver</dc:title>"
            "<dc:creator>Abdullah Ahmed, Mohamed Ali, Ahmed Amgad</dc:creator>"
            "</cp:coreProperties>"
        )
        app_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">'
            "<Application>CIE478 Report Builder</Application></Properties>"
        )
        styles_xml = (
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:styles xmlns:w="{NS_W}">'
            '<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>'
            '<w:sz w:val="21"/><w:szCs w:val="21"/></w:rPr></w:rPrDefault></w:docDefaults>'
            '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>'
            '<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/>'
            '<w:pPr><w:keepNext/><w:pageBreakBefore/><w:outlineLvl w:val="0"/></w:pPr>'
            '<w:rPr><w:rFonts w:ascii="Cambria" w:hAnsi="Cambria"/><w:b/><w:color w:val="1F3864"/><w:sz w:val="32"/></w:rPr></w:style>'
            '<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/>'
            '<w:pPr><w:keepNext/><w:outlineLvl w:val="1"/></w:pPr>'
            '<w:rPr><w:rFonts w:ascii="Cambria" w:hAnsi="Cambria"/><w:b/><w:color w:val="2E5597"/><w:sz w:val="26"/></w:rPr></w:style>'
            '<w:style w:type="paragraph" w:styleId="Heading3"><w:name w:val="heading 3"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/>'
            '<w:pPr><w:keepNext/><w:outlineLvl w:val="2"/></w:pPr>'
            '<w:rPr><w:rFonts w:ascii="Cambria" w:hAnsi="Cambria"/><w:b/><w:color w:val="2E5597"/><w:sz w:val="23"/></w:rPr></w:style>'
            '<w:style w:type="paragraph" w:styleId="Heading4"><w:name w:val="heading 4"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/>'
            '<w:pPr><w:keepNext/><w:outlineLvl w:val="3"/></w:pPr>'
            '<w:rPr><w:b/><w:color w:val="333333"/><w:sz w:val="21"/></w:rPr></w:style>'
            "</w:styles>"
        )
        footer_xml = (
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:ftr xmlns:w="{NS_W}">'
            '<w:p><w:pPr><w:jc w:val="center"/></w:pPr>'
            '<w:r><w:rPr><w:color w:val="555555"/><w:sz w:val="18"/></w:rPr><w:t xml:space="preserve">Page </w:t></w:r>'
            '<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r><w:r><w:fldChar w:fldCharType="separate"/></w:r><w:r><w:t>1</w:t></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r>'
            '<w:r><w:rPr><w:color w:val="555555"/><w:sz w:val="18"/></w:rPr><w:t xml:space="preserve"> of </w:t></w:r>'
            '<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText xml:space="preserve"> NUMPAGES </w:instrText></w:r><w:r><w:fldChar w:fldCharType="separate"/></w:r><w:r><w:t>1</w:t></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r>'
            "</w:p></w:ftr>"
        )
        doc_rels = [
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">',
            '<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>',
            '<Relationship Id="rIdFooter1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>',
        ]
        media_files: list[tuple[str, bytes]] = []
        for idx, (rid, data, _, _) in enumerate(self.media.values(), start=1):
            fname = f"media/image{idx}.png"
            doc_rels.append(f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="{fname}"/>')
            media_files.append((f"word/{fname}", data))
        doc_rels.append("</Relationships>")

        sect_pr = (
            "<w:sectPr>"
            '<w:footerReference w:type="default" r:id="rIdFooter1"/>'
            '<w:pgSz w:w="11906" w:h="16838"/>'
            '<w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1134" w:header="720" w:footer="720" w:gutter="0"/>'
            "<w:titlePg/>"
            "</w:sectPr>"
        )
        doc_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<w:document xmlns:w="{NS_W}" xmlns:r="{NS_R}" xmlns:wp="{NS_WP}" xmlns:a="{NS_A}" xmlns:pic="{NS_PIC}">'
            f"<w:body>{''.join(self.body)}{sect_pr}</w:body></w:document>"
        )

        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", content_types.encode("utf-8"))
            zf.writestr("_rels/.rels", root_rels.encode("utf-8"))
            zf.writestr("docProps/core.xml", core_xml.encode("utf-8"))
            zf.writestr("docProps/app.xml", app_xml.encode("utf-8"))
            zf.writestr("word/styles.xml", styles_xml.encode("utf-8"))
            zf.writestr("word/footer1.xml", footer_xml.encode("utf-8"))
            zf.writestr("word/_rels/document.xml.rels", "\n".join(doc_rels).encode("utf-8"))
            zf.writestr("word/document.xml", doc_xml.encode("utf-8"))
            for mpath, mbytes in media_files:
                zf.writestr(mpath, mbytes)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    EQ_DIR.mkdir(parents=True, exist_ok=True)
    for old in EQ_DIR.glob("*.png"):
        old.unlink()

    md = MD_PATH.read_text(encoding="utf-8")
    headings, blocks = parse_markdown_blocks(md)

    html_doc = render_html_document(headings, blocks)
    HTML_PATH.write_text(html_doc, encoding="utf-8")

    docx = _DocxBuilder()
    docx.build_blocks(headings, blocks)
    docx.save(DOCX_PATH)

    docx_mb = DOCX_PATH.stat().st_size / (1024 * 1024)
    print(f"Wrote {HTML_PATH} ({_eq_counter[0]} equation PNGs)")
    print(f"Wrote {DOCX_PATH} ({docx_mb:.2f} MB, {len(docx.media)} embedded PNGs)")


if __name__ == "__main__":
    main()
