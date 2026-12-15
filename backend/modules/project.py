"""Project files: the data and the choices made in the app, in one file.

A project file (.automator) is a ZIP with:
  project.json     the settings (see main.project_state): which data, the
                   cleaning, quality fixes, widget choices, the dashboard and
                   the model settings
  data.parquet     the original data
  cleaned.parquet  the cleaned data, if the missing values were filled in

Nothing in it is code: the trained model isn't stored (loading pickled
models from a file someone sends you could run their code), so it's trained
again from the saved settings when the project is opened. Passwords, API
keys and links aren't stored either: the data itself is.
"""
import io
import json
import math
import zipfile

import pandas as pd

FORMAT = "automator_project"
VERSION = 1
EXTENSION = "automator"
MEMBERS = {"project.json", "data.parquet", "cleaned.parquet"}
MAX_UNCOMPRESSED = 2 * 1024 ** 3  # 2 GB unpacked
MAX_RATIO = 200  # a member this much bigger than its packed size is a "ZIP bomb"


class ProjectError(ValueError):
    """A file that isn't a readable project, explained for the user."""


# ── JSON-safe values ─────────────────────────────────────────────────────────
def json_safe(value):
    """value as plain JSON data (tuples become lists), or raise TypeError."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TypeError("not a finite number")
        return value
    if hasattr(value, "item") and not isinstance(value, (list, tuple, dict)):  # numpy scalars
        return json_safe(value.item())
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    raise TypeError(f"{type(value).__name__} can't be saved")


def keep_safe(mapping):
    """The entries of a dict whose values can be saved; the others are left out."""
    out = {}
    for key, value in mapping.items():
        try:
            out[str(key)] = json_safe(value)
        except TypeError:
            continue
    return out


# ── Data ─────────────────────────────────────────────────────────────────────
def _frame_bytes(df):
    """Parquet bytes, with the column names kept in project.json (Parquet wants text names)."""
    frame = df.copy()
    frame.columns = [f"c{i}" for i in range(frame.shape[1])]
    frame = frame.reset_index(drop=True)
    for col in frame.columns:
        if frame[col].dtype == object:
            try:
                import pyarrow as pa

                pa.array(frame[col], from_pandas=True)
            except Exception:  # mixed types: keep the values as text
                frame[col] = frame[col].map(lambda v: v if v is None or (isinstance(v, float) and math.isnan(v)) else str(v))
    buf = io.BytesIO()
    frame.to_parquet(buf, index=False)
    return buf.getvalue()


def _column_names(df):
    names = []
    for name in df.columns:
        try:
            names.append(json_safe(name))
        except TypeError:
            names.append(str(name))
    return names


def _read_frame(content, names):
    df = pd.read_parquet(io.BytesIO(content))
    if len(names) != df.shape[1]:
        raise ProjectError("the data in the project doesn't match its column list.")
    df.columns = names
    return df


# ── Writing and reading ──────────────────────────────────────────────────────
def to_bytes(state, raw, cleaned=None):
    """A project file. state: the JSON-safe settings (see main.project_state)."""
    manifest = {"format": FORMAT, "version": VERSION, **state,
                "columns": _column_names(raw),
                "cleaned_columns": _column_names(cleaned) if cleaned is not None else None}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("project.json", json.dumps(manifest, indent=1, ensure_ascii=False))
        z.writestr("data.parquet", _frame_bytes(raw))
        if cleaned is not None:
            z.writestr("cleaned.parquet", _frame_bytes(cleaned))
    return buf.getvalue()


def from_bytes(content):
    """(manifest, raw DataFrame, cleaned DataFrame or None) from a project file."""
    try:
        z = zipfile.ZipFile(io.BytesIO(content))
    except zipfile.BadZipFile:
        raise ProjectError("this isn't a project file (it should be a .automator file saved from the app).") from None
    with z:
        infos = {i.filename: i for i in z.infolist()}
        unknown = set(infos) - MEMBERS
        if unknown or "project.json" not in infos or "data.parquet" not in infos:
            raise ProjectError("this isn't a project file saved from the app.")
        total = sum(i.file_size for i in infos.values())
        if total > MAX_UNCOMPRESSED or any(
            i.compress_size and i.file_size / i.compress_size > MAX_RATIO for i in infos.values()
        ):
            raise ProjectError("the project is too large to open.")
        try:
            manifest = json.loads(z.read("project.json"))
        except ValueError:
            raise ProjectError("the project's settings are damaged.") from None
        if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
            raise ProjectError("this isn't a project file saved from the app.")
        if manifest.get("version", 0) > VERSION:
            raise ProjectError("this project was saved by a newer version of the app.")
        try:
            raw = _read_frame(z.read("data.parquet"), manifest.get("columns") or [])
            cleaned = None
            if "cleaned.parquet" in infos and manifest.get("cleaned_columns"):
                cleaned = _read_frame(z.read("cleaned.parquet"), manifest["cleaned_columns"])
        except ProjectError:
            raise
        except Exception as e:
            raise ProjectError(f"the project's data couldn't be read: {e}") from None
    return manifest, raw, cleaned
