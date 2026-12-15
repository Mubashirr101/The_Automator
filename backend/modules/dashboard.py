# Dashboard export
#
# A dashboard is a list of cards (a title plus blocks: key figures, tables,
# charts, text). This module turns them into:
#   - a single stand-alone HTML file: interactive plotly charts, works offline
#     (plotly.js is embedded), light or dark, prints cleanly to PDF
#   - an Excel workbook: one sheet per table, chart images where there are
#     some, and optionally the data itself
# It knows nothing about Streamlit: main.py builds the cards.
import base64
import html
import io
import re
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

from modules.DataViz import THEMES

MAX_TABLE_ROWS = 100  # rows of a table shown in the HTML file
MAX_EMBEDDED_DATA_BYTES = 20 * 1024 * 1024  # CSV embedded in the HTML file
EXCEL_MAX_ROWS = 1_048_575  # Excel's limit, minus the header row

# page and card colours around the charts (cards match the chart background)
PAGE_COLORS = {
    "light": {"page": "#F4F5FB", "card": "#FFFFFF", "border": "#E5E7EB", "muted": "#4B5563",
              "head": "#F9FAFB", "link": "#4338CA", "ok": "#047857", "warn": "#B45309", "bad": "#B91C1C"},
    "dark": {"page": "#07090D", "card": "#0E1117", "border": "#2A2F3D", "muted": "#9CA3AF",
             "head": "#151925", "link": "#A5B4FC", "ok": "#34D399", "warn": "#FBBF24", "bad": "#F87171"},
}


@dataclass
class Block:
    """One piece of a card.

    kind: "kpis" (content: [(label, value, hint)]), "table" (DataFrame),
    "plotly" (figure), "image" (PNG bytes), "text" (Markdown), "note" (plain
    text, shown small), or "alert" (content: (level, Markdown), level is
    "ok", "warn" or "bad")."""

    kind: str
    content: object = None
    caption: str = ""
    title: str = ""  # optional subheading inside the card
    index: bool = False  # tables: show the index (e.g. column names of a statistics table)


@dataclass
class Card:
    title: str
    blocks: list = field(default_factory=list)
    width: str = "half"  # "half" or "full"
    skipped: str = ""  # why the card can't be shown with this data (it's left out of exports)


# ── Formatting ───────────────────────────────────────────────────────────────
def format_value(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if not np.isfinite(value):
            return str(value)
        if value != 0 and (abs(value) >= 1e12 or abs(value) < 1e-4):
            return f"{value:.4g}"
        return f"{value:,.4f}".rstrip("0").rstrip(".")
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d") if value == value.normalize() else str(value)
    return str(value)


def display_table(table, index=False, max_rows=MAX_TABLE_ROWS):
    """(table of formatted strings, note) for showing a DataFrame."""
    note = ""
    if len(table) > max_rows:
        note = f"First {max_rows:,} of {len(table):,} rows."
        table = table.head(max_rows)
    shown = table.reset_index() if index else table.reset_index(drop=True)
    shown = shown.copy()
    shown.columns = [str(c) for c in shown.columns]
    for col in shown.columns:
        shown[col] = [format_value(v) for v in shown[col].tolist()]
    return shown, note


def markdown_html(text):
    """Markdown to HTML, with raw HTML in the text escaped (it may come from anyone)."""
    from markdown_it import MarkdownIt

    return MarkdownIt("commonmark", {"html": False, "linkify": False}).enable("table").render(text or "")


def style_plotly(fig, theme):
    """A copy of a plotly figure, coloured for the dashboard's theme."""
    import plotly.graph_objects as go

    colors = THEMES[theme]
    fig = go.Figure(fig)
    fig.update_layout(
        template="plotly_dark" if theme == "dark" else "plotly_white",
        paper_bgcolor=colors["background"],
        plot_bgcolor=colors["background"],
        font={"color": colors["text"], "family": "Inter, system-ui, -apple-system, Segoe UI, sans-serif"},
        colorway=colors["palette"],
        margin={"l": 50, "r": 20, "t": 50 if fig.layout.title.text else 20, "b": 45},
        autosize=True,
        width=None,
    )
    fig.update_xaxes(gridcolor=colors["grid"], zerolinecolor=colors["grid"], linecolor=colors["grid"])
    fig.update_yaxes(gridcolor=colors["grid"], zerolinecolor=colors["grid"], linecolor=colors["grid"])
    return fig


# ── HTML ─────────────────────────────────────────────────────────────────────
CSS = """
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--page);color:var(--text);font:15px/1.55 Inter,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
 -webkit-print-color-adjust:exact;print-color-adjust:exact}
main{max-width:1280px;margin:0 auto;padding:40px 28px 56px}
header{margin-bottom:28px}
h1{font-size:2rem;line-height:1.2;margin:0 0 8px;letter-spacing:-.01em}
.meta{color:var(--muted);font-size:.9rem;margin:0}
.description{margin-top:14px;max-width:80ch}
.description p{margin:.4em 0}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}
.card{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:20px 22px;min-width:0}
.card.full{grid-column:1/-1}
.card h2{font-size:1.1rem;margin:0 0 14px}
.card h3{font-size:.95rem;margin:18px 0 8px}
.block+.block{margin-top:16px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
.kpi{border:1px solid var(--border);border-radius:10px;padding:12px 14px}
.kpi .label{color:var(--muted);font-size:.85rem}
.kpi .value{font-size:1.6rem;font-weight:600;line-height:1.3;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
.kpi .hint{color:var(--muted);font-size:.8rem}
.table-wrap{overflow:auto;max-height:520px;border:1px solid var(--border);border-radius:8px}
table{border-collapse:collapse;width:100%;font-size:.85rem;font-variant-numeric:tabular-nums}
th,td{padding:6px 10px;border-bottom:1px solid var(--border);text-align:left;white-space:nowrap}
th.num{text-align:right}
th{position:sticky;top:0;background:var(--head);font-weight:600;z-index:1}
td.num{text-align:right}
tr:last-child td{border-bottom:0}
.caption,.note{color:var(--muted);font-size:.82rem;margin:6px 0 0}
.chart{width:100%;min-height:360px}
img{max-width:100%;height:auto;display:block;margin:0 auto;border-radius:6px}
.card.full img{max-width:min(100%,900px)}
.alert{border-left:4px solid var(--ok);padding:10px 14px;border-radius:6px;background:var(--head)}
.alert.warn{border-color:var(--warn)}.alert.bad{border-color:var(--bad)}
.alert p{margin:.3em 0}
a{color:var(--link)}
.text p{margin:.5em 0}.text :first-child{margin-top:0}
footer{margin-top:36px;color:var(--muted);font-size:.8rem;display:flex;gap:16px;flex-wrap:wrap;justify-content:space-between}
@media screen and (max-width:900px){.grid{grid-template-columns:1fr}main{padding:24px 16px}}
@media print{
 html,body{background:var(--page)}
 main{max-width:none;padding:12mm}
 .grid{gap:12px}
 .card{break-inside:avoid;page-break-inside:avoid;padding:14px 16px}
 .chart{min-height:0}
 .table-wrap{max-height:none;overflow:visible}
 footer .download{display:none}
 @page{size:A4 landscape;margin:0}
}
"""


def _theme_vars(theme):
    colors, page = THEMES[theme], PAGE_COLORS[theme]
    return ":root{" + ";".join([
        f"--page:{page['page']}", f"--card:{page['card']}", f"--border:{page['border']}",
        f"--text:{colors['text']}", f"--muted:{page['muted']}", f"--head:{page['head']}",
        f"--link:{page['link']}", f"--ok:{page['ok']}", f"--warn:{page['warn']}", f"--bad:{page['bad']}",
        f"color-scheme:{theme}",
    ]) + "}"


def _table_html(df, index):
    shown, note = display_table(df, index=index)
    numeric = {str(c) for c in (df.reset_index() if index else df).select_dtypes("number").columns}
    head = "".join(f'<th class="num">{html.escape(c)}</th>' if c in numeric else f"<th>{html.escape(c)}</th>"
                   for c in shown.columns)
    rows = []
    for values in shown.itertuples(index=False):
        cells = "".join(
            f'<td class="num">{html.escape(v)}</td>' if c in numeric else f"<td>{html.escape(v)}</td>"
            for c, v in zip(shown.columns, values)
        )
        rows.append(f"<tr>{cells}</tr>")
    table = f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    return table + (f'<p class="note">{html.escape(note)}</p>' if note else "")


def _block_html(block, theme, chart_id):
    parts = []
    if block.title:
        parts.append(f"<h3>{html.escape(block.title)}</h3>")
    kind, content = block.kind, block.content
    if kind == "kpis":
        cells = []
        for label, value, hint in content:
            cells.append(
                f'<div class="kpi"><div class="label">{html.escape(str(label))}</div>'
                f'<div class="value">{html.escape(str(value))}</div>'
                + (f'<div class="hint">{html.escape(str(hint))}</div>' if hint else "") + "</div>"
            )
        parts.append(f'<div class="kpis">{"".join(cells)}</div>')
    elif kind == "table":
        parts.append(_table_html(content, block.index))
    elif kind == "plotly":
        fig = style_plotly(content, theme)
        height = int(fig.layout.height or 420)
        fig.update_layout(height=height)
        parts.append(fig.to_html(
            full_html=False, include_plotlyjs=False, div_id=chart_id, default_width="100%",
            default_height=f"{height}px",
            config={"displaylogo": False, "responsive": True,
                    "toImageButtonOptions": {"format": "png", "scale": 2}},
        ))
    elif kind == "image":
        data = base64.b64encode(content).decode("ascii")
        parts.append(f'<img alt="{html.escape(block.caption or "chart")}" src="data:image/png;base64,{data}">')
    elif kind == "text":
        parts.append(f'<div class="text">{markdown_html(content)}</div>')
    elif kind == "note":
        parts.append(f'<p class="note">{html.escape(str(content))}</p>')
    elif kind == "alert":
        level, text = content
        parts.append(f'<div class="alert {html.escape(level)}">{markdown_html(text)}</div>')
    if block.caption:
        parts.append(f'<p class="caption">{html.escape(block.caption)}</p>')
    return f'<div class="block">{"".join(parts)}</div>'


def plotly_script(mode):
    """<script> tag(s) for plotly.js: embedded ("inline", works offline) or from a CDN."""
    if mode == "cdn":
        import plotly

        return f'<script src="https://cdn.plot.ly/plotly-{plotly.__version__}.min.js" charset="utf-8"></script>'
    from plotly.offline import get_plotlyjs

    # "</script" can't appear inside an inline script
    return "<script>" + get_plotlyjs().replace("</script", "<\\/script") + "</script>"


def to_html(title, cards, theme="light", description="", meta=(), plotly_js="inline",
            data=None, data_name="data", generated=None):
    """The dashboard as a stand-alone HTML document (a str).

    meta: short facts shown under the title (source, rows, ...).
    data: optional DataFrame offered as a CSV download inside the file."""
    theme = theme if theme in THEMES else "light"
    generated = generated or datetime.now()
    cards = [c for c in cards if not c.skipped]
    body, n_charts = [], 0
    for card in cards:
        blocks = []
        for block in card.blocks:
            chart_id = f"chart-{n_charts}" if block.kind == "plotly" else None
            n_charts += block.kind == "plotly"
            blocks.append(_block_html(block, theme, chart_id))
        width = "full" if card.width == "full" else "half"
        heading = f"<h2>{html.escape(card.title)}</h2>" if card.title else ""
        body.append(f'<section class="card {width}">{heading}{"".join(blocks)}</section>')

    facts = [html.escape(str(m)) for m in meta if m]
    facts.append("Created " + generated.strftime("%d %b %Y, %H:%M"))
    download = ""
    if data is not None:
        csv = data.to_csv(index=False).encode("utf-8")
        if len(csv) <= MAX_EMBEDDED_DATA_BYTES:
            href = "data:text/csv;charset=utf-8;base64," + base64.b64encode(csv).decode("ascii")
            name = html.escape(safe_filename(data_name) + ".csv")
            download = f'<a class="download" download="{name}" href="{href}">Download the data (CSV, {len(data):,} rows)</a>'

    scripts = plotly_script(plotly_js) if n_charts else ""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="generator" content="The Automator">
<title>{html.escape(title)}</title>
<style>{_theme_vars(theme)}{CSS}</style>
{scripts}
</head>
<body>
<main>
<header>
<h1>{html.escape(title)}</h1>
<p class="meta">{" · ".join(facts)}</p>
{f'<div class="description">{markdown_html(description)}</div>' if description.strip() else ""}
</header>
<div class="grid">
{"".join(body)}
</div>
<footer><span>Made with The Automator</span>{download}</footer>
</main>
</body>
</html>
"""


def safe_filename(name):
    name = re.sub(r"[^\w\-]+", "_", str(name)).strip("_")
    return name[:80] or "dashboard"


# ── Excel ────────────────────────────────────────────────────────────────────
def _sheet_name(title, used):
    base = re.sub(r"[\[\]:*?/\\]", "", str(title)).strip()[:31] or "Sheet"
    name, n = base, 2
    while name.lower() in used:
        suffix = f" ({n})"
        name, n = base[: 31 - len(suffix)] + suffix, n + 1
    used.add(name.lower())
    return name


def _excel_safe(df):
    """Values Excel can store: no time zones, no objects it can't write."""
    df = df.copy()
    for col in df.columns:
        s = df[col]
        if isinstance(s.dtype, pd.DatetimeTZDtype):
            df[col] = s.dt.tz_localize(None)
        elif s.dtype == object:
            df[col] = s.map(lambda v: v if v is None or isinstance(v, (str, int, float, bool, pd.Timestamp))
                            else str(v))
    return df


def to_excel(title, cards, description="", meta=(), data=None, data_sheet="Data"):
    """The dashboard as an .xlsx workbook (bytes): a summary sheet, one sheet
    per card with its tables and chart images, and optionally the data."""
    from openpyxl.drawing.image import Image as XlImage
    from openpyxl.styles import Alignment, Font

    cards = [c for c in cards if not c.skipped]
    out = io.BytesIO()
    used = set()
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        book = writer.book
        summary = book.create_sheet(_sheet_name("Dashboard", used))
        summary["A1"] = title
        summary["A1"].font = Font(size=16, bold=True)
        row = 2
        for fact in [*meta, "Created " + datetime.now().strftime("%d %b %Y, %H:%M")]:
            if fact:
                summary.cell(row=row, column=1, value=str(fact)).font = Font(color="666666")
                row += 1
        if description.strip():
            row += 1
            cell = summary.cell(row=row, column=1, value=description.strip())
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            row += 1
        row += 1
        summary.cell(row=row, column=1, value="Contents").font = Font(bold=True)
        row += 1
        contents_row = row
        summary.column_dimensions["A"].width = 48
        summary.column_dimensions["B"].width = 22
        summary.column_dimensions["C"].width = 40

        for card in cards:
            sheet_title = None
            row_at = 1
            sheet = None
            for block in card.blocks:
                if block.kind == "kpis":
                    # key figures go on the summary sheet
                    summary.cell(row=contents_row, column=1, value=card.title).font = Font(bold=True)
                    contents_row += 1
                    for label, value, hint in block.content:
                        summary.cell(row=contents_row, column=1, value=str(label))
                        summary.cell(row=contents_row, column=2, value=str(value))
                        summary.cell(row=contents_row, column=3, value=str(hint or ""))
                        contents_row += 1
                    contents_row += 1
                    continue
                if block.kind not in ("table", "image", "text", "alert", "note"):
                    continue
                if sheet is None:
                    sheet_title = _sheet_name(card.title, used)
                    sheet = book.create_sheet(sheet_title)
                    sheet.cell(row=1, column=1, value=card.title).font = Font(size=14, bold=True)
                    row_at = 3
                    summary.cell(row=contents_row, column=1, value=card.title)
                    link = summary.cell(row=contents_row, column=2, value=f"Sheet: {sheet_title}")
                    link.hyperlink = f"#'{sheet_title}'!A1"
                    link.font = Font(color="4338CA", underline="single")
                    contents_row += 1
                if block.title:
                    sheet.cell(row=row_at, column=1, value=block.title).font = Font(bold=True)
                    row_at += 1
                if block.kind == "table":
                    table = _excel_safe(block.content.reset_index() if block.index else block.content)
                    table.columns = [str(c) for c in table.columns]
                    table.head(EXCEL_MAX_ROWS).to_excel(writer, sheet_name=sheet_title, startrow=row_at - 1,
                                                        index=False)
                    for i, col in enumerate(table.columns, start=1):
                        width = min(max(len(col), *(len(format_value(v)) for v in table[col].head(200))) + 2, 50) \
                            if len(table) else len(col) + 2
                        letter = sheet.cell(row=row_at, column=i).column_letter
                        sheet.column_dimensions[letter].width = max(sheet.column_dimensions[letter].width or 0, width)
                    row_at += min(len(table), EXCEL_MAX_ROWS) + 2
                elif block.kind == "image":
                    image = XlImage(io.BytesIO(block.content))
                    scale = min(1.0, 900 / max(image.width, 1))
                    image.width, image.height = image.width * scale, image.height * scale
                    sheet.add_image(image, f"A{row_at}")
                    row_at += int(image.height / 20) + 2
                else:
                    text = block.content[1] if block.kind == "alert" else block.content
                    text = re.sub(r"\*\*(.+?)\*\*", r"\1", str(text))
                    cell = sheet.cell(row=row_at, column=1, value=text)
                    cell.alignment = Alignment(wrap_text=False)
                    row_at += 2
                if block.caption:
                    sheet.cell(row=row_at - 1, column=1, value=block.caption).font = Font(italic=True, color="666666")
                    row_at += 1
            if any(b.kind == "plotly" for b in card.blocks):
                summary.cell(row=contents_row, column=1, value=card.title)
                summary.cell(row=contents_row, column=2, value="Interactive chart: see the HTML dashboard")
                contents_row += 1

        if data is not None:
            name = _sheet_name(data_sheet, used)
            _excel_safe(data).head(EXCEL_MAX_ROWS).to_excel(writer, sheet_name=name, index=False)
            writer.sheets[name].freeze_panes = "A2"
        if "Sheet" in book.sheetnames and len(book.sheetnames) > 1:
            del book["Sheet"]
        book.active = book.sheetnames.index(summary.title)
    return out.getvalue()
