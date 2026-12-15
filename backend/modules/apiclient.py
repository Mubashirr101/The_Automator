# Loading data from web APIs ("live data sources").
#
#   request = ApiRequest(url="https://api.example.com/v1/orders", auth="bearer", secret="...")
#   result = fetch(request)          # -> FetchResult with a DataFrame in .df
#
# What it handles:
#   - JSON (a list of records, records nested under a key such as "data" or
#     "results", column-oriented JSON, GeoJSON, objects keyed by id or date),
#     JSON lines, and CSV
#   - nested fields, flattened into columns such as "address.city"
#   - authentication: bearer token, API key in a header or in the URL,
#     username and password
#   - pagination: page numbers, offset/limit, a "next" URL or cursor in the
#     response, or a Link header
#   - polite retries on "too many requests" / "service unavailable"
#
# Safety: only http(s) URLs to public addresses are fetched, so the app can't
# be used to reach machines on the server's private network (cloud metadata
# endpoints, databases, admin pages). Set AUTOMATOR_ALLOW_PRIVATE_URLS=1 to
# allow private addresses, e.g. for an API running on your own machine.
# Secrets are only sent to the API: they are never logged or included in
# error messages.
import io
import ipaddress
import json
import os
import re
import socket
import time
from dataclasses import dataclass, field
from urllib.parse import parse_qsl, unquote, urlencode, urljoin, urlsplit, urlunsplit

import numpy as np
import pandas as pd
import requests

TIMEOUT = (10, 30)  # seconds: connecting, then waiting for data
MAX_RESPONSE_BYTES = 50 * 1024 * 1024  # one response
MAX_TOTAL_BYTES = 200 * 1024 * 1024  # all pages together
MAX_ROWS = 1_000_000
MAX_PAGES = 100  # hard limit, whatever the request asks for
MAX_REDIRECTS = 5
MAX_RETRIES = 2  # after a 429 / 503 response
MAX_RETRY_WAIT = 10  # seconds
FLATTEN_LEVELS = 3  # nested objects deeper than this stay as JSON text

AUTH_TYPES = {
    "none": "None",
    "bearer": "Bearer token",
    "header": "API key in a header",
    "query": "API key in the URL",
    "basic": "Username and password",
}
PAGINATION_TYPES = {
    "none": "None (one request)",
    "page": "Page number (?page=1, 2, 3...)",
    "offset": "Offset and limit (?offset=0&limit=100...)",
    "next_url": "Next-page URL in the response",
    "cursor": "Cursor in the response",
    "link_header": "Link header (e.g. GitHub)",
}


def private_urls_allowed():
    return os.environ.get("AUTOMATOR_ALLOW_PRIVATE_URLS", "").lower() in ("1", "true", "yes")


class ApiError(Exception):
    """A problem fetching or reading the data, explained for the user."""


@dataclass(frozen=True)
class ApiRequest:
    url: str
    method: str = "GET"  # GET or POST
    headers: tuple = ()  # (name, value) pairs
    body: str = ""  # JSON body for POST
    auth: str = "none"  # a key of AUTH_TYPES
    auth_name: str = ""  # header or URL parameter name for an API key
    secret: str = field(default="", repr=False)  # token, key or password
    username: str = ""
    records_path: str = ""  # dotted path to the records, e.g. "data.items"; "" finds it
    pagination: str = "none"  # a key of PAGINATION_TYPES
    page_param: str = "page"  # page number, offset or cursor parameter
    page_start: int = 1
    limit_param: str = "limit"
    page_size: int = 100
    next_path: str = "next"  # where the next URL / cursor is in the response
    max_pages: int = 10

    def describe(self):
        """A short name for the source, e.g. api.github.com/repos/pandas-dev/pandas/issues."""
        parts = urlsplit(self.url)
        path = parts.path.rstrip("/")
        name = parts.netloc + path
        return name if len(name) <= 60 else parts.netloc + "/…" + path[-(58 - len(parts.netloc)):]


@dataclass
class FetchResult:
    df: pd.DataFrame
    pages: int
    n_bytes: int
    seconds: float
    records_path: str  # where the records were found ("" = the top level)
    fetched_at: float  # time.time()
    notes: list = field(default_factory=list)


# ── URL safety ───────────────────────────────────────────────────────────────
def check_url(url):
    """Raise ApiError unless url is http(s) on a public address."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise ApiError("the URL must start with http:// or https://.")
    if not parts.hostname:
        raise ApiError("the URL has no host name.")
    check_host(parts.hostname, parts.port or (443 if parts.scheme == "https" else 80))


def check_host(hostname, port):
    """Raise ApiError if hostname is a private, local or unknown address (unless allowed)."""
    if private_urls_allowed():
        return
    try:
        infos = socket.getaddrinfo(hostname, port)
    except socket.gaierror:
        raise ApiError(f"couldn't find the host {hostname}. Check the address.") from None
    for info in infos:
        address = ipaddress.ip_address(info[4][0].split("%")[0])
        if not address.is_global or address.is_multicast:
            raise ApiError(
                f"{hostname} is a private or local address, which isn't allowed. To use a "
                "service on your own machine or network, start the app with "
                "AUTOMATOR_ALLOW_PRIVATE_URLS=1."
            )


def redact(url, request):
    """The URL without the API key, for messages."""
    if request.auth != "query" or not request.secret:
        return url
    parts = urlsplit(url)
    query = [(k, "***" if v == request.secret else v) for k, v in parse_qsl(parts.query, keep_blank_values=True)]
    return urlunsplit(parts._replace(query=urlencode(query, safe="*")))


def with_params(url, params):
    """url with params added (replacing any of the same name)."""
    if not params:
        return url
    parts = urlsplit(url)
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k not in params]
    query += [(k, str(v)) for k, v in params.items()]
    return urlunsplit(parts._replace(query=urlencode(query)))


# ── HTTP ─────────────────────────────────────────────────────────────────────
def _session(request):
    session = requests.Session()
    session.headers["Accept"] = "application/json, text/csv;q=0.9, */*;q=0.8"
    for name, value in request.headers:
        session.headers[name] = value
    if request.auth == "bearer":
        session.headers["Authorization"] = f"Bearer {request.secret}"
    elif request.auth == "header":
        session.headers[request.auth_name or "X-API-Key"] = request.secret
    elif request.auth == "basic":
        session.auth = (request.username, request.secret)
    return session


def _get(session, request, url):
    """One HTTP response, following redirects (each one checked) and
    retrying briefly when the API asks us to slow down."""
    if request.auth == "query":
        url = with_params(url, {request.auth_name or "api_key": request.secret})
    body = None
    if request.method == "POST" and request.body.strip():
        try:
            body = json.loads(request.body)
        except json.JSONDecodeError as e:
            raise ApiError(f"the request body isn't valid JSON: {e}") from None
    for attempt in range(MAX_RETRIES + 1):
        current, method = url, request.method
        for _ in range(MAX_REDIRECTS + 1):
            check_url(current)
            try:
                response = session.request(
                    method, current, json=body if method == "POST" else None,
                    timeout=TIMEOUT, allow_redirects=False, stream=True,
                )
            except requests.Timeout:
                raise ApiError(f"{urlsplit(current).netloc} didn't answer in time.") from None
            except requests.ConnectionError:
                raise ApiError(f"couldn't connect to {urlsplit(current).netloc}.") from None
            except requests.RequestException as e:
                raise ApiError(f"the request failed: {type(e).__name__}.") from None
            if response.is_redirect:
                current = urljoin(current, response.headers["Location"])
                if response.status_code in (301, 302, 303):
                    method, body = "GET", None
                response.close()
                continue
            break
        else:
            raise ApiError("too many redirects.")
        if response.status_code in (429, 503) and attempt < MAX_RETRIES:
            wait = response.headers.get("Retry-After", "")
            wait = min(float(wait), MAX_RETRY_WAIT) if wait.replace(".", "", 1).isdigit() else 2 ** attempt
            response.close()
            time.sleep(wait)
            continue
        break
    if response.status_code >= 400:
        status = response.status_code
        if status == 403 and response.headers.get("X-RateLimit-Remaining") == "0":
            status = 429  # GitHub-style rate limit
        try:
            detail = _api_message(response.raw.read(4096, decode_content=True))
        except Exception:
            detail = ""
        response.close()
        if len(request.secret) >= 4:  # (a very short one would mangle the text)
            detail = detail.replace(request.secret, "***")
        raise ApiError(_status_message(status, redact(current, request), detail))
    return response, _read(response)


def _api_message(content):
    """The API's own explanation of an error, if it gives one."""
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return ""
    if isinstance(data, dict):
        for key in ("message", "error_description", "error", "detail", "title", "reason"):
            value = data.get(key)
            if isinstance(value, dict):
                value = value.get("message")
            if isinstance(value, str) and value.strip():
                return value.strip()[:300]
    return ""


def _status_message(status, url, detail=""):
    reason = {
        400: "the API didn't accept the request (400 Bad Request). Check the URL parameters or body.",
        401: "the API needs authentication (401 Unauthorized). Check the token, key or password.",
        403: "the API refused access (403 Forbidden). Check the key's permissions.",
        404: "nothing was found at this URL (404 Not Found).",
        405: "this URL doesn't accept that method (405). Try GET or POST.",
        429: "the API's rate limit was reached (429 Too Many Requests). Try again later.",
    }.get(status)
    if reason is None:
        reason = f"the API returned an error (HTTP {status})" + (
            ": it may be down, try again later." if status >= 500 else "."
        )
    if detail:
        reason += f"\n\nThe API says: {detail}"
    return f"{reason}\n\nURL: {url}"


def _read(response):
    declared = response.headers.get("Content-Length")
    if declared and declared.isdigit() and int(declared) > MAX_RESPONSE_BYTES:
        response.close()
        raise ApiError(f"the response is larger than {MAX_RESPONSE_BYTES // 2**20} MB.")
    chunks, size = [], 0
    for chunk in response.iter_content(65536):
        size += len(chunk)
        if size > MAX_RESPONSE_BYTES:
            response.close()
            raise ApiError(f"the response is larger than {MAX_RESPONSE_BYTES // 2**20} MB.")
        chunks.append(chunk)
    return b"".join(chunks)


# ── Reading the response ─────────────────────────────────────────────────────
def parse_body(content, content_type="", csv_reader=None):
    """('json', parsed) or ('table', DataFrame) from a response body."""
    text_start = content[:1024].lstrip()[:1]
    if "json" in content_type or text_start in (b"{", b"["):
        try:
            return "json", json.loads(content)
        except json.JSONDecodeError:
            pass
        # JSON lines: one object per line
        try:
            lines = [json.loads(line) for line in content.splitlines() if line.strip()]
            return "json", lines
        except json.JSONDecodeError:
            raise ApiError("the response looks like JSON but couldn't be read.") from None
    if not content.strip():
        raise ApiError("the response is empty.")
    if text_start == b"<":
        raise ApiError("the response is a web page (HTML or XML), not data. Check the URL.")
    try:
        df = csv_reader(content) if csv_reader else pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise ApiError(f"the response isn't JSON, and couldn't be read as CSV: {e}") from None
    return "table", df


def get_path(data, path):
    """data["a"]["b"][0] for path "a.b.0"."""
    for part in [p for p in path.split(".") if p]:
        if isinstance(data, dict) and part in data:
            data = data[part]
        elif isinstance(data, list) and part.lstrip("-").isdigit() and -len(data) <= int(part) < len(data):
            data = data[int(part)]
        else:
            raise ApiError(f'"{path}" isn\'t in the response (stopped at "{part}").')
    return data


def _is_records(value):
    return isinstance(value, list) and len(value) > 0 and all(isinstance(v, dict) for v in value[:50])


def _is_columns(value):
    # {"time": [...], "temp": [...]}: column-oriented data of equal-length lists
    if not isinstance(value, dict) or len(value) < 2:
        return False
    lengths = {len(v) for v in value.values() if isinstance(v, list)}
    n_lists = sum(isinstance(v, list) for v in value.values())
    return n_lists >= 2 and n_lists >= 0.8 * len(value) and len(lengths) == 1 and lengths.pop() > 1


def _is_keyed_records(value):
    # {"2024-01-02": {...}, "2024-01-03": {...}}: records keyed by id or date
    return isinstance(value, dict) and len(value) >= 5 and all(isinstance(v, dict) for v in value.values())


RECORD_KEYS = {"data", "results", "items", "records", "rows", "entries", "features", "hits", "values", "list"}


def find_records(data):
    """(path, records) for the largest table-like part of a JSON response."""
    candidates = []

    def visit(value, path, depth):
        # an empty list under a usual name means "no rows" (not "one object")
        empty_records = value == [] and path.rsplit(".", 1)[-1].lower() in RECORD_KEYS
        if _is_records(value) or _is_columns(value) or _is_keyed_records(value) or empty_records:
            size = len(next(iter(value.values()))) if _is_columns(value) else len(value)
            candidates.append((size, -depth, path, value))
        if depth >= 4:
            return
        if isinstance(value, dict):
            for key, child in value.items():
                visit(child, f"{path}.{key}" if path else str(key), depth + 1)

    visit(data, "", 0)
    if candidates:
        _, _, path, records = max(candidates, key=lambda c: (c[0], c[1]))
        return path, records
    return "", data


def to_frame(records):
    """A DataFrame from JSON records, with nested fields flattened."""
    if isinstance(records, dict):
        if records.get("type") == "FeatureCollection" and isinstance(records.get("features"), list):
            records = geojson_records(records["features"])
        elif _is_columns(records):
            return _tidy(pd.DataFrame({k: v for k, v in records.items() if isinstance(v, list)}))
        elif _is_keyed_records(records):
            rows = [{"key": key, **value} for key, value in records.items()]
            return _tidy(pd.json_normalize(rows, max_level=FLATTEN_LEVELS))
        else:
            records = [records]  # a single object: one row
    if not isinstance(records, list):
        return _tidy(pd.DataFrame({"value": [records]}))
    if records and all(isinstance(r, dict) for r in records[:50]):
        if records[0].get("type") == "Feature" and "geometry" in records[0]:
            records = geojson_records(records)
        return _tidy(pd.json_normalize(records, max_level=FLATTEN_LEVELS))
    if records and all(isinstance(r, list) for r in records[:50]):
        return _tidy(pd.DataFrame(records))
    return _tidy(pd.DataFrame({"value": records}))


def geojson_records(features):
    rows = []
    for feature in features:
        row = dict(feature.get("properties") or {})
        if "id" in feature and "id" not in row:
            row["id"] = feature["id"]
        geometry = feature.get("geometry") or {}
        coords = geometry.get("coordinates")
        if geometry.get("type") == "Point" and isinstance(coords, list) and len(coords) >= 2:
            row["longitude"], row["latitude"] = coords[0], coords[1]
            if len(coords) > 2:
                row["elevation"] = coords[2]
        elif geometry:
            row["geometry"] = geometry
        rows.append(row)
    return rows


def _tidy(df):
    df.columns = [str(c) for c in df.columns]
    for col in df.columns[df.dtypes == object]:
        values = df[col]
        sample = values.dropna().head(200)
        if sample.empty:
            continue
        # lists / objects in a cell can't be analysed: keep them as JSON text
        if sample.map(lambda v: isinstance(v, (list, dict))).any():
            df[col] = values.map(
                lambda v: json.dumps(v, ensure_ascii=False, default=str) if isinstance(v, (list, dict)) else v
            )
            continue
        # numbers sent as text ("12.5") become numbers
        if sample.map(lambda v: isinstance(v, str)).all() and not sample.str.match(r"0\d").any():
            # (codes with leading zeros, like "00501", stay text)
            numbers = pd.to_numeric(values, errors="coerce")
            if numbers.notna().sum() == values.notna().sum():
                df[col] = numbers
    return df


# ── Downloading a file ───────────────────────────────────────────────────────
@dataclass
class Download:
    content: bytes
    content_type: str
    url: str  # after redirects
    filename: str  # from the server, or the URL


def download(url, headers=()):
    """A file's bytes from a public http(s) URL (same checks and limits as fetch)."""
    request = ApiRequest(url=url.strip(), headers=tuple(headers))
    session = _session(request)
    try:
        response, content = _get(session, request, request.url)
    finally:
        session.close()
    disposition = response.headers.get("Content-Disposition", "")
    filename = ""
    match = re.search(r"filename\*=UTF-8''([^;]+)", disposition) or re.search(r'filename="?([^";]+)"?', disposition)
    if match:
        filename = unquote(match.group(1)).strip()
    if not filename:
        filename = unquote(urlsplit(response.url or request.url).path.rstrip("/").rsplit("/", 1)[-1])
    return Download(content, response.headers.get("Content-Type", ""), response.url or request.url, filename)


# ── Fetching ─────────────────────────────────────────────────────────────────
def fetch(request, csv_reader=None, progress=None):
    """Fetch every page of a request and return the data as a FetchResult."""
    started = time.perf_counter()
    report = progress or (lambda page, rows: None)
    if request.pagination not in PAGINATION_TYPES or request.auth not in AUTH_TYPES:
        raise ApiError("unknown pagination or authentication type.")
    if request.auth != "none" and not request.secret:
        raise ApiError("enter the token, key or password for the chosen authentication.")
    max_pages = 1 if request.pagination == "none" else max(1, min(int(request.max_pages), MAX_PAGES))
    session = _session(request)

    frames, notes = [], []
    total_bytes = n_rows = 0
    records_path = request.records_path.strip()
    url = request.url.strip()
    cursor = None
    previous_page = None
    page = 0
    try:
        for page in range(max_pages):
            page_url = url
            if request.pagination == "page":
                page_url = with_params(url, {request.page_param: request.page_start + page})
            elif request.pagination == "offset":
                page_url = with_params(url, {request.page_param: page * request.page_size,
                                             request.limit_param: request.page_size})
            elif request.pagination == "cursor" and cursor is not None:
                page_url = with_params(url, {request.page_param: cursor})

            response, content = _get(session, request, page_url)
            total_bytes += len(content)
            if total_bytes > MAX_TOTAL_BYTES:
                raise ApiError(f"the pages add up to more than {MAX_TOTAL_BYTES // 2**20} MB.")
            kind, data = parse_body(content, response.headers.get("Content-Type", ""), csv_reader)
            if kind == "table":
                df = data
                if request.pagination not in ("none", "page", "offset", "link_header"):
                    raise ApiError("this pagination type needs JSON responses.")
            else:
                if not records_path:
                    records_path, records = find_records(data)
                else:
                    records = get_path(data, records_path)
                df = to_frame(records)
            if df.empty and page > 0:
                break  # ran out of pages
            # an API that ignores the page parameter returns the same page forever
            signature = pd.util.hash_pandas_object(df.astype(str), index=False).sum() if len(df) else None
            if signature is not None and signature == previous_page:
                notes.append("The API returned the same page twice, so it may not support this "
                             "pagination: only the first copy was kept.")
                break
            previous_page = signature
            frames.append(df)
            n_rows += len(df)
            report(page + 1, n_rows)
            if n_rows >= MAX_ROWS:
                notes.append(f"Stopped at {MAX_ROWS:,} rows.")
                break

            # where is the next page?
            if request.pagination == "none":
                break
            if request.pagination in ("page", "offset") and (df.empty or len(df) < request.page_size and request.pagination == "offset"):
                break
            if request.pagination == "link_header":
                next_link = response.links.get("next", {}).get("url")
                if not next_link:
                    break
                url = urljoin(page_url, next_link)
            elif request.pagination in ("next_url", "cursor"):
                try:
                    pointer = get_path(data, request.next_path)
                except ApiError:
                    pointer = None
                if pointer in (None, "", False):
                    break
                if request.pagination == "next_url":
                    url = urljoin(page_url, str(pointer))
                else:
                    cursor = pointer
        else:
            if max_pages > 1:
                notes.append(f"Stopped after {max_pages} pages; there may be more. "
                             "Raise the page limit to fetch them.")
    finally:
        session.close()

    frames = [f for f in frames if not f.empty]
    if not frames:
        raise ApiError("the response has no rows of data." + (
            f' (Looked in "{records_path}".)' if records_path else ""))
    df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    if n_rows > MAX_ROWS:
        df = df.head(MAX_ROWS)
    df = df.replace([np.inf, -np.inf], np.nan)
    return FetchResult(
        df=df.reset_index(drop=True),
        pages=len(frames),
        n_bytes=total_bytes,
        seconds=time.perf_counter() - started,
        records_path=records_path,
        fetched_at=time.time(),
        notes=notes,
    )
