# Reading data from files, links and pasted text.
#
#   info = inspect(name, content)         what the file is, and its sheets / tables / files
#   df, note = read(name, content, options)
#
# File types: CSV, TSV and other delimited text; Excel (.xlsx, .xlsm, .xls) with
# one or more sheets; JSON and JSON lines; Parquet; ZIP files holding any of
# these; SQLite databases. The type is recognised from the file's first bytes,
# so a wrong or missing extension doesn't matter.
#
# Links: share links from Google Sheets, Google Drive, Dropbox, GitHub and
# OneDrive are turned into direct download links (see download_url).
import csv
import decimal
import hashlib
import io
import json
import os
import re
import sqlite3
import tempfile
import threading
import uuid
import zipfile
from dataclasses import dataclass, field
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import numpy as np
import pandas as pd

from modules import apiclient

UPLOAD_TYPES = ["csv", "tsv", "txt", "xlsx", "xlsm", "xls", "json", "jsonl", "ndjson",
                "parquet", "zip", "db", "sqlite", "sqlite3"]
HEADER_SEARCH_ROWS = 30  # rows searched for the header row in a spreadsheet
MAX_HEADER_CHOICES = 20
MAX_ZIP_MEMBER_BYTES = 500 * 1024 * 1024  # uncompressed, per file in a ZIP
DEFAULT_ROW_LIMIT = 100_000  # database tables / queries
ALL_SHEETS = "__all__"


class SourceError(ValueError):
    """A problem reading the data, explained for the user."""


@dataclass
class FileInfo:
    kind: str  # "text", "excel", "json", "parquet", "zip", "sqlite"
    sheets: list = field(default_factory=list)  # excel: [(name, rows, columns)]
    members: list = field(default_factory=list)  # zip: data files inside
    tables: list = field(default_factory=list)  # sqlite: tables and views


# ── What is this file? ───────────────────────────────────────────────────────
def detect_kind(name, content):
    head = content[:16]
    if head.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as z:
                names = set(z.namelist())
        except zipfile.BadZipFile:
            raise SourceError("the file looks like a ZIP or Excel file but is damaged.") from None
        return "excel" if "xl/workbook.xml" in names else "zip"
    if head.startswith(b"\xd0\xcf\x11\xe0"):
        return "excel"  # old .xls
    if head.startswith(b"PAR1"):
        return "parquet"
    if head.startswith(b"SQLite format 3\x00"):
        return "sqlite"
    extension = os.path.splitext(str(name).lower())[1].lstrip(".")
    if extension in ("json", "jsonl", "ndjson", "geojson"):
        return "json"
    if content.lstrip()[:1] in (b"{", b"[") and extension not in ("csv", "tsv", "txt"):
        return "json"
    return "text"


def inspect(name, content):
    if not content or not content.strip(b"\x00 \t\r\n"):
        raise SourceError("the file is empty.")
    kind = detect_kind(name, content)
    if kind == "excel":
        return FileInfo(kind, sheets=excel_sheets(content))
    if kind == "zip":
        return FileInfo(kind, members=zip_members(content))
    if kind == "sqlite":
        return FileInfo(kind, tables=sqlite_tables(content))
    return FileInfo(kind)


def read(name, content, options=None):
    """(DataFrame, note) for a file. options: sheet, header_row, member, table, query, limit."""
    options = dict(options or {})
    kind = detect_kind(name, content)
    note = ""
    if kind == "text":
        df = read_delimited(content)
    elif kind == "json":
        try:
            parsed = apiclient.parse_body(content, "application/json")[1]
        except apiclient.ApiError as e:
            raise SourceError(str(e)) from None
        path, records = apiclient.find_records(parsed)
        df = apiclient.to_frame(records)
        if path:
            note = f'Records read from "{path}".'
    elif kind == "parquet":
        try:
            df = pd.read_parquet(io.BytesIO(content))
        except Exception as e:
            raise SourceError(f"couldn't read the Parquet file: {e}") from None
    elif kind == "excel":
        df, note = read_excel(content, options.get("sheet"), options.get("header_row", "auto"))
    elif kind == "zip":
        member = options.get("member") or default_member(zip_members(content))
        inner_name, inner = zip_read(content, member)
        if detect_kind(inner_name, inner) in ("zip", "sqlite"):
            raise SourceError("ZIP files inside ZIP files, and databases in ZIP files, aren't supported.")
        df, inner_note = read(inner_name, inner, options)
        note = " ".join(filter(None, [f"Read {member} from the ZIP file.", inner_note]))
    elif kind == "sqlite":
        df, note = read_sqlite(content, options.get("table"), options.get("query"),
                               options.get("limit", DEFAULT_ROW_LIMIT))
    if df.empty and len(df.columns) == 0:
        raise SourceError("no data found in the file.")
    if df.empty:
        raise SourceError("the file has column headers but no data rows.")
    return normalise(df), note


# ── Delimited text ───────────────────────────────────────────────────────────
NUMBER = r"-?\d{1,3}(,\d{3})+(\.\d+)?|-?\d+(\.\d+)?"


def decode(content):
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return content.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    return content.decode("latin-1", errors="replace"), "latin-1"


def read_delimited(content):
    """CSV, TSV, or text with ; or | between values. Handles a UTF-8 BOM,
    Latin-1 / Windows-1252 text and "1,234"-style thousands separators."""
    if not content.strip():
        raise SourceError("the file is empty.")
    head, encoding = decode(content[:65536])
    sep = ","
    try:
        sep = csv.Sniffer().sniff(head.split("\n", 1)[0], delimiters=",;\t|").delimiter
    except csv.Error:
        pass
    try:
        df = pd.read_csv(io.BytesIO(content), sep=sep, encoding=encoding, low_memory=False)
    except pd.errors.EmptyDataError:
        raise SourceError("the file is empty.") from None
    except Exception as e:
        raise SourceError(f"couldn't read it as a table of values: {e}") from None
    if df.columns.empty:
        raise SourceError("no columns found.")
    df.columns = [str(c).strip() for c in df.columns]
    # trailing delimiters create empty "Unnamed: n" columns
    empty_unnamed = [c for c in df.columns if c.startswith("Unnamed: ") and df[c].isna().all()]
    df = df.drop(columns=empty_unnamed)
    # "95,080" style numbers come in as text: convert columns that are all such numbers
    for col in df.columns[df.dtypes == object]:
        sample = df[col].head(500).dropna().astype(str)
        if sample.empty or not sample.str.fullmatch(NUMBER).all():
            continue
        values = df[col].dropna().astype(str)
        if values.str.fullmatch(NUMBER).all():
            df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", "", regex=False), errors="coerce")
    return df


def read_pasted(text):
    """A table pasted from a spreadsheet (tab-separated), a web page, CSV text,
    or a Markdown table."""
    lines = [line for line in text.strip("\n").splitlines() if line.strip()]
    if not lines:
        raise SourceError("paste a table first.")
    if all(line.strip().startswith("|") for line in lines[:3]):
        rows = []
        for line in lines:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                continue  # the |---|---| line
            rows.append("\t".join(cells))
        lines = rows
    body = "\n".join(lines).encode("utf-8")
    if len(lines) < 2:
        raise SourceError("paste at least two lines: the column names and one row of data.")
    if "\t" in lines[0]:
        df = pd.read_csv(io.BytesIO(body), sep="\t", dtype=str, keep_default_na=True)
        df.columns = [str(c).strip() for c in df.columns]
        # spreadsheets copy numbers as shown ("1,234", "12%"): parse what parses
        for col in df.columns:
            values = df[col].dropna().str.strip()
            numbers = pd.to_numeric(values.str.replace(r"[,\s]", "", regex=True), errors="coerce")
            if len(values) and numbers.notna().all():
                df[col] = pd.to_numeric(df[col].str.replace(r"[,\s]", "", regex=True), errors="coerce")
        return df
    return read_delimited(body)


# ── Excel ────────────────────────────────────────────────────────────────────
# The last few workbooks read, so listing the sheets, offering header rows and
# reading the data parse a workbook once instead of three times.
_WORKBOOKS = {}
_WORKBOOKS_KEPT = 2
_workbooks_lock = threading.Lock()


def _excel_engine():
    """"calamine" (a Rust reader, 5-10x faster than openpyxl) when installed."""
    import importlib.util

    return "calamine" if importlib.util.find_spec("python_calamine") else None


def _read_workbook(content):
    engine = _excel_engine()
    try:
        try:
            return pd.read_excel(io.BytesIO(content), sheet_name=None, header=None, engine=engine)
        except ImportError:
            raise
        except Exception:
            if engine is None:
                raise
            # a file calamine can't read: try pandas' usual reader
            return pd.read_excel(io.BytesIO(content), sheet_name=None, header=None)
    except ImportError as e:
        raise SourceError(f"reading Excel files needs an extra package: {e}") from None
    except ValueError as e:
        raise SourceError(str(e)) from None
    except Exception as e:
        raise SourceError(f"couldn't read the Excel file: {e}") from None


def _excel_grids(content, sheets=None):
    """{sheet: grid DataFrame with no header} for the chosen (or all) sheets.
    The grids are shared: callers mustn't change them in place."""
    key = hashlib.sha1(content).hexdigest()
    with _workbooks_lock:
        grids = _WORKBOOKS.pop(key, None)
        if grids is None:
            grids = _read_workbook(content)
        _WORKBOOKS[key] = grids  # most recently used last
        while len(_WORKBOOKS) > _WORKBOOKS_KEPT:
            _WORKBOOKS.pop(next(iter(_WORKBOOKS)))
    if sheets is None:
        return dict(grids)
    if sheets not in grids:
        raise SourceError(f'the workbook has no sheet called "{sheets}".')
    return {sheets: grids[sheets]}


def excel_sheets(content):
    """[(sheet name, data rows, columns)] for the sheets that hold anything."""
    out = []
    for name, grid in _excel_grids(content).items():
        grid = grid.dropna(how="all").dropna(axis=1, how="all")
        if not grid.empty:
            out.append((str(name), max(len(grid) - 1, 0), grid.shape[1]))
    if not out:
        raise SourceError("every sheet in the workbook is empty.")
    return out


def detect_header_row(grid):
    """0-based row label of the likely header in a sheet: the first row that
    is (nearly) as wide as the table and mostly text. Title rows above a
    table have only a cell or two, so they're skipped."""
    rows = grid.dropna(how="all").head(HEADER_SEARCH_ROWS)
    if rows.empty:
        return None
    filled = rows.notna().sum(axis=1)
    widest = filled.max()
    for label, row in rows.iterrows():
        values = row.dropna()
        if len(values) < max(1, 0.6 * widest):
            continue
        texts = sum(isinstance(v, str) for v in values)
        if texts >= 0.6 * len(values):
            return label
        break  # a full row of numbers: the data starts here, so there's no header
    return None


def grid_to_frame(grid, header_row="auto"):
    """A sheet's cells as a table. header_row: "auto", a 0-based row label, or None (no header)."""
    grid = grid.dropna(how="all").dropna(axis=1, how="all")
    if grid.empty:
        return pd.DataFrame(), None
    if header_row == "auto":
        header_row = detect_header_row(grid)
    if header_row is None:
        df = grid.copy()
        df.columns = [f"Column {i + 1}" for i in range(df.shape[1])]
    else:
        if header_row not in grid.index:
            raise SourceError(f"row {header_row + 1} is empty or beyond the end of the sheet.")
        names = grid.loc[header_row]
        df = grid.loc[grid.index > header_row].copy()
        df.columns = unique_names(names)
        df = df.dropna(how="all")
    df = df.reset_index(drop=True)
    # cells come in as objects: let pandas find numbers and dates
    df = df.infer_objects()
    for col in df.columns[df.dtypes == object]:
        values = df[col].dropna()
        if len(values) and values.map(lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)).all():
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df, header_row


def unique_names(values):
    names, seen = [], {}
    for i, value in enumerate(values):
        if value is None or (pd.api.types.is_scalar(value) and pd.isna(value)) or str(value).strip() == "":
            name = f"Column {i + 1}"
        elif isinstance(value, float) and value.is_integer():
            name = str(int(value))
        elif isinstance(value, pd.Timestamp):
            name = value.strftime("%Y-%m-%d") if value == value.normalize() else str(value)
        else:
            name = str(value).strip()
        count = seen.get(name, 0) + 1
        seen[name] = count
        names.append(name if count == 1 else f"{name} ({count})")
    return names


def read_excel(content, sheet=None, header_row="auto"):
    """One sheet, or all of them stacked (sheet=ALL_SHEETS) with a "sheet" column.
    header_row: "auto", a 1-based row number as Excel shows it, or None."""
    sheets = [name for name, _, _ in excel_sheets(content)]
    sheet = sheet if sheet is not None else sheets[0]
    chosen = sheets if sheet == ALL_SHEETS else [sheet]
    missing = [s for s in chosen if s not in sheets]
    if missing:
        raise SourceError(f'the workbook has no sheet called "{missing[0]}" (or it is empty).')
    row_label = header_row - 1 if isinstance(header_row, int) else header_row
    frames, used = {}, {}
    grids = _excel_grids(content, None)
    by_name = {str(k): v for k, v in grids.items()}
    for name in chosen:
        df, used_row = grid_to_frame(by_name[name], row_label)
        if not df.empty:
            frames[name], used[name] = df, used_row
    if not frames:
        raise SourceError("no data rows found under the header row.")

    def header_note(row):
        return "no header row" if row is None else f"column names from row {row + 1}"

    if len(chosen) == 1:
        return frames[chosen[0]], f"Sheet \"{chosen[0]}\": {header_note(used[chosen[0]])}."
    # stack the sheets shaped like the first one (sharing at least half its columns)
    first_columns = set(next(iter(frames.values())).columns)
    skipped = [name for name, df in frames.items()
               if len(first_columns & set(df.columns)) < 0.5 * len(first_columns)]
    frames = {name: df for name, df in frames.items() if name not in skipped}
    column_sets = {tuple(df.columns) for df in frames.values()}
    stacked = pd.concat(
        [df.assign(**{"\0sheet": name}) for name, df in frames.items()], ignore_index=True, sort=False
    )
    sheet_col = "sheet" if "sheet" not in stacked.columns else "source sheet"
    stacked = stacked.rename(columns={"\0sheet": sheet_col})
    stacked = stacked[[sheet_col] + [c for c in stacked.columns if c != sheet_col]]
    note = f"{len(frames)} sheets stacked, with a \"{sheet_col}\" column saying which sheet each row came from."
    if skipped:
        note += " Skipped (different columns): " + ", ".join(skipped) + "."
    if len(column_sets) > 1:
        common = set.intersection(*(set(c) for c in column_sets))
        only_some = sorted({c for cols in column_sets for c in cols} - common)
        note += (" The sheets don't all have the same columns, so some rows are empty in: "
                 + ", ".join(only_some[:8]) + ("..." if len(only_some) > 8 else "") + ".")
    return stacked.infer_objects(), note


def header_choices(content, sheet):
    """Header row options for the UI: ("auto", text), then rows 1..N, then no header."""
    sheets = [name for name, _, _ in excel_sheets(content)]
    first = sheets[0] if sheet in (None, ALL_SHEETS) else sheet
    grid = _excel_grids(content, None)
    grid = {str(k): v for k, v in grid.items()}[first]
    detected = detect_header_row(grid.dropna(how="all").dropna(axis=1, how="all"))
    auto = "Found automatically: " + ("no header row" if detected is None else f"row {detected + 1}")
    rows = [r for r in grid.dropna(how="all").index[:MAX_HEADER_CHOICES]]
    return [("auto", auto)] + [(int(r) + 1, f"Row {int(r) + 1}") for r in rows] + [(None, "No header row")]


# ── ZIP ──────────────────────────────────────────────────────────────────────
DATA_EXTENSIONS = (".csv", ".tsv", ".txt", ".xlsx", ".xlsm", ".xls", ".json", ".jsonl", ".ndjson", ".parquet")


def zip_members(content):
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        members = [
            (info.filename, info.file_size)
            for info in z.infolist()
            if not info.is_dir()
            and not info.filename.startswith(("__MACOSX/", "."))
            and "/." not in info.filename
            and info.filename.lower().endswith(DATA_EXTENSIONS)
        ]
    if not members:
        raise SourceError("the ZIP file has no CSV, Excel, JSON or Parquet files in it.")
    return members


def default_member(members):
    return max(members, key=lambda m: m[1])[0]


def zip_read(content, member):
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        try:
            info = z.getinfo(member)
        except KeyError:
            raise SourceError(f"{member} isn't in the ZIP file.") from None
        if info.file_size > MAX_ZIP_MEMBER_BYTES:
            raise SourceError(f"{member} is larger than {MAX_ZIP_MEMBER_BYTES // 2**20} MB uncompressed.")
        with z.open(info) as f:
            data = f.read(MAX_ZIP_MEMBER_BYTES + 1)
        if len(data) > MAX_ZIP_MEMBER_BYTES:
            raise SourceError(f"{member} is larger than {MAX_ZIP_MEMBER_BYTES // 2**20} MB uncompressed.")
    return member, data


# ── SQLite files ─────────────────────────────────────────────────────────────
class _SqliteFile:
    """An uploaded SQLite database, opened read-only from a temporary copy."""

    def __init__(self, content):
        self.path = os.path.join(tempfile.gettempdir(), f"automator-{uuid.uuid4().hex}.sqlite")
        with open(self.path, "wb") as f:
            f.write(content)

    def __enter__(self):
        try:
            self.connection = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
            self.connection.execute("SELECT name FROM sqlite_master LIMIT 1")
        except sqlite3.DatabaseError as e:
            self.__exit__()
            raise SourceError(f"couldn't open the SQLite file: {e}") from None
        return self.connection

    def __exit__(self, *exc):
        if getattr(self, "connection", None) is not None:
            self.connection.close()
        try:
            os.remove(self.path)
        except OSError:
            pass


def sqlite_tables(content):
    with _SqliteFile(content) as db:
        rows = db.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') "
            "AND name NOT LIKE 'sqlite_%' ORDER BY type, name"
        ).fetchall()
    if not rows:
        raise SourceError("the database has no tables.")
    return [name for (name,) in rows]


def read_sqlite(content, table=None, query=None, limit=DEFAULT_ROW_LIMIT):
    from modules.databases import check_read_only  # same rules as other databases

    with _SqliteFile(content) as db:
        if query and query.strip():
            try:
                sql = check_read_only(query)
            except ValueError as e:
                raise SourceError(str(e)) from None
            what = "the query"
        else:
            tables = [name for (name,) in db.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')").fetchall()]
            table = table or (tables[0] if tables else None)
            if table not in tables:
                raise SourceError(f'the database has no table called "{table}".')
            sql = 'SELECT * FROM "' + table.replace('"', '""') + '"'
            what = f'table "{table}"'
        try:
            cursor = db.execute(sql)
            columns = [d[0] for d in cursor.description or []]
            rows = cursor.fetchmany(limit + 1)
        except sqlite3.Error as e:
            raise SourceError(f"the database refused the query: {e}") from None
    truncated = len(rows) > limit
    df = pd.DataFrame(rows[:limit], columns=unique_names(columns))
    note = f"Read {what}." + (f" Only the first {limit:,} rows were loaded." if truncated else "")
    return df, note


# ── Links ────────────────────────────────────────────────────────────────────
def download_url(url):
    """(direct download URL, kind of link) for a share link; other URLs as they are."""
    url = url.strip()
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    path = parts.path
    if host == "docs.google.com" and "/spreadsheets/" in path:
        published = re.search(r"/spreadsheets/d/e/([\w-]+)", path)
        if published:
            return f"https://docs.google.com/spreadsheets/d/e/{published.group(1)}/pub?output=xlsx", "google_sheet"
        sheet = re.search(r"/spreadsheets/d/([\w-]+)", path)
        if sheet:
            # the whole workbook as Excel, so every tab can be chosen
            return f"https://docs.google.com/spreadsheets/d/{sheet.group(1)}/export?format=xlsx", "google_sheet"
    if host == "drive.google.com":
        file_id = re.search(r"/file/d/([\w-]+)", path)
        file_id = file_id.group(1) if file_id else dict(parse_qsl(parts.query)).get("id")
        if file_id:
            return f"https://drive.google.com/uc?export=download&id={file_id}", "google_drive"
    if host.endswith("dropbox.com"):
        query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k not in ("dl", "raw")]
        return urlunsplit(parts._replace(query=urlencode(query + [("dl", "1")]))), "dropbox"
    if host == "github.com" and "/blob/" in path:
        owner_repo, _, rest = path.lstrip("/").partition("/blob/")
        return f"https://raw.githubusercontent.com/{owner_repo}/{rest}", "github"
    if host in ("1drv.ms", "onedrive.live.com") or host.endswith(".sharepoint.com"):
        query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k != "download"]
        return urlunsplit(parts._replace(query=urlencode(query + [("download", "1")]))), "onedrive"
    return url, "file"


LINK_HELP = {
    "google_sheet": "The sheet must be shared as \"Anyone with the link can view\" (Share → General access), "
    "or published to the web (File → Share → Publish to web).",
    "google_drive": "The file must be shared as \"Anyone with the link can view\".",
    "dropbox": "The link must be a Dropbox share link that anyone can open.",
    "onedrive": "The link must be a OneDrive / SharePoint share link that anyone can open.",
}


def fetch_link(url):
    """(file name, bytes, kind of link) for a file link or share link."""
    target, link_kind = download_url(url)
    try:
        got = apiclient.download(target)
    except apiclient.ApiError as e:
        raise SourceError(f"{e}" + (f"\n\n{LINK_HELP[link_kind]}" if link_kind in LINK_HELP else "")) from None
    content = got.content
    if content.lstrip()[:1] == b"<" and b"<html" in content[:2048].lower():
        hint = LINK_HELP.get(link_kind, "Use a direct link to the file itself, not to a page that shows it.")
        raise SourceError(f"the link opens a web page, not a data file. {hint}")
    name = got.filename or "download"
    if link_kind == "google_sheet" and not name.lower().endswith(".xlsx"):
        name = "Google Sheet.xlsx"
    return name, content, link_kind


# ── Tidying ──────────────────────────────────────────────────────────────────
def normalise(df):
    """Types the rest of the app handles: unique text column names, plain
    object columns instead of categoricals, numbers instead of Decimals,
    time-zone-free datetimes, and no infinite values."""
    df = df.copy()
    df.columns = unique_names(df.columns)
    for col in df.columns:
        s = df[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            df[col] = s.astype(object).where(s.notna(), None)
        elif isinstance(s.dtype, pd.DatetimeTZDtype):
            df[col] = s.dt.tz_convert("UTC").dt.tz_localize(None)
        elif s.dtype == object:
            sample = s.dropna().head(200)
            if len(sample) and sample.map(lambda v: isinstance(v, decimal.Decimal)).all():
                df[col] = pd.to_numeric(s.map(lambda v: float(v) if v is not None else np.nan), errors="coerce")
            elif len(sample) and sample.map(lambda v: isinstance(v, (bytes, bytearray, memoryview))).any():
                df[col] = s.map(lambda v: bytes(v).hex() if isinstance(v, (bytes, bytearray, memoryview)) else v)
            elif len(sample) and sample.map(lambda v: isinstance(v, (list, dict))).any():
                df[col] = s.map(lambda v: json.dumps(v, default=str) if isinstance(v, (list, dict)) else v)
            elif len(sample) and not sample.map(lambda v: isinstance(v, (str, int, float, bool))).all():
                df[col] = s.map(lambda v: v if v is None or isinstance(v, (str, int, float, bool)) else str(v))
    numeric = df.select_dtypes(include="number").columns
    if len(numeric):
        df[numeric] = df[numeric].replace([np.inf, -np.inf], np.nan)
    return df
