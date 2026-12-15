# Loading data from databases: PostgreSQL, MySQL / MariaDB, SQLite (a file on
# the server), BigQuery and Snowflake, through SQLAlchemy.
#
#   conn = DbConnection(kind="postgresql", host="db.example.com", database="shop",
#                       username="analyst", password="...")
#   tables = list_tables(conn)
#   df, truncated = run_query(conn, table="orders")         # or sql="SELECT ..."
#
# Read-only: only one SELECT-type statement is accepted, and where the database
# supports it the session itself is read-only. Rows are limited
# (DEFAULT_ROW_LIMIT unless asked otherwise).
#
# Safety: like API URLs, hosts on private or local networks are refused unless
# the app is started with AUTOMATOR_ALLOW_PRIVATE_URLS=1, so a deployed app
# can't be used to probe the server's network. Passwords are never logged or
# shown in error messages.
import json
import re
from dataclasses import dataclass, field

import pandas as pd

from modules import apiclient
from modules.sources import DEFAULT_ROW_LIMIT, normalise, unique_names

MAX_ROW_LIMIT = 1_000_000
CONNECT_TIMEOUT = 10  # seconds
QUERY_TIMEOUT = 120  # seconds, where the driver supports it

DB_TYPES = {
    "postgresql": {"label": "PostgreSQL", "port": 5432, "package": "psycopg2-binary"},
    "mysql": {"label": "MySQL / MariaDB", "port": 3306, "package": "pymysql"},
    "sqlite": {"label": "SQLite (a file on the server)", "port": 0, "package": None},
    "bigquery": {"label": "Google BigQuery", "port": 0, "package": "sqlalchemy-bigquery"},
    "snowflake": {"label": "Snowflake", "port": 0, "package": "snowflake-sqlalchemy"},
}
READ_ONLY_START = ("select", "with", "show", "describe", "desc", "explain", "values", "table", "pragma")


class DbError(ValueError):
    """A problem connecting or querying, explained for the user."""


@dataclass(frozen=True)
class DbConnection:
    kind: str  # a key of DB_TYPES
    host: str = ""
    port: int = 0
    database: str = ""  # SQLite: the file's path; BigQuery: the dataset
    username: str = ""
    password: str = field(default="", repr=False)
    schema: str = ""
    account: str = ""  # Snowflake account identifier
    warehouse: str = ""  # Snowflake
    role: str = ""  # Snowflake
    project: str = ""  # BigQuery project
    credentials_json: str = field(default="", repr=False)  # BigQuery service account key
    url: str = field(default="", repr=False)  # a full SQLAlchemy URL instead of the fields

    def describe(self):
        if self.url:
            from sqlalchemy.engine import make_url

            try:
                u = make_url(self.url)
                backend = {"postgres": "postgresql", "mariadb": "mysql"}.get(u.get_backend_name(), u.get_backend_name())
                label = DB_TYPES.get(backend, {"label": backend}).get("label").split(" (")[0].split(" /")[0]
                return f"{label} · {u.host or ''}/{u.database or ''}".replace(" · /", " · ")
            except Exception:
                return "database"
        label = DB_TYPES[self.kind]["label"].split(" (")[0]
        if self.kind == "sqlite":
            return f"SQLite · {self.database.rsplit('/', 1)[-1]}"
        if self.kind == "bigquery":
            return f"BigQuery · {self.project}.{self.database}".rstrip(".")
        if self.kind == "snowflake":
            return f"Snowflake · {self.account}/{self.database}"
        return f"{label} · {self.host}/{self.database}"


def check_read_only(sql):
    """The query, if it's a single statement that only reads; else DbError."""
    text = re.sub(r"--[^\n]*|/\*.*?\*/", " ", sql, flags=re.S).strip().rstrip(";").strip()
    if not text:
        raise DbError("enter a query.")
    # a ; outside quotes means more than one statement
    if ";" in re.sub(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|`[^`]*`", "", text):
        raise DbError("run one statement at a time.")
    first = text.split(None, 1)[0].lower()
    if first not in READ_ONLY_START:
        raise DbError("only queries that read data (SELECT, WITH, SHOW...) can be run here.")
    return text


def _url_and_args(conn):
    from sqlalchemy.engine import URL, make_url

    if conn.url:
        try:
            url = make_url(conn.url)
        except Exception:
            raise DbError("the connection URL isn't valid, e.g. postgresql://user:password@host:5432/database") from None
        kind = {"postgres": "postgresql", "mariadb": "mysql"}.get(url.get_backend_name(), url.get_backend_name())
        # use the drivers this app installs when the URL names none
        if url.drivername in ("postgresql", "postgres"):
            url = url.set(drivername="postgresql+psycopg2")
        elif url.drivername in ("mysql", "mariadb"):
            url = url.set(drivername="mysql+pymysql")
        if url.host:
            _check_host(url.host, url.port or DB_TYPES.get(kind, {}).get("port") or 443)
        if kind == "sqlite" and not apiclient.private_urls_allowed():
            raise DbError("opening files on the server isn't allowed. Upload the SQLite file instead, "
                          "or start the app with AUTOMATOR_ALLOW_PRIVATE_URLS=1.")
        return url, ({"connect_args": _connect_args(kind)} if kind in ("postgresql", "mysql") else {}), kind
    kind = conn.kind
    if kind not in DB_TYPES:
        raise DbError("unknown database type.")
    if kind in ("postgresql", "mysql"):
        if not conn.host or not conn.database:
            raise DbError("enter the host and the database name.")
        port = int(conn.port or DB_TYPES[kind]["port"])
        _check_host(conn.host, port)
        driver = "postgresql+psycopg2" if kind == "postgresql" else "mysql+pymysql"
        url = URL.create(driver, username=conn.username or None, password=conn.password or None,
                         host=conn.host, port=port, database=conn.database)
        return url, {"connect_args": _connect_args(kind)}, kind
    if kind == "sqlite":
        if not conn.database:
            raise DbError("enter the path of the SQLite file on the server.")
        if not apiclient.private_urls_allowed():
            raise DbError("opening files on the server isn't allowed. Upload the SQLite file instead, "
                          "or start the app with AUTOMATOR_ALLOW_PRIVATE_URLS=1.")
        return make_url(f"sqlite:///file:{conn.database}?mode=ro&uri=true"), {}, kind
    if kind == "bigquery":
        if not conn.project:
            raise DbError("enter the Google Cloud project.")
        url = make_url(f"bigquery://{conn.project}" + (f"/{conn.database}" if conn.database else ""))
        args = {}
        if conn.credentials_json.strip():
            try:
                args["credentials_info"] = json.loads(conn.credentials_json)
            except json.JSONDecodeError:
                raise DbError("the service account key isn't valid JSON.") from None
        return url, args, kind
    if kind == "snowflake":
        if not conn.account or not conn.username:
            raise DbError("enter the account identifier and the user name.")
        query = {k: v for k, v in (("warehouse", conn.warehouse), ("role", conn.role)) if v}
        database = "/".join(p for p in (conn.database, conn.schema) if p) or None
        url = URL.create("snowflake", username=conn.username, password=conn.password or None,
                         host=conn.account, database=database, query=query)
        return url, {"connect_args": {"login_timeout": CONNECT_TIMEOUT, "network_timeout": QUERY_TIMEOUT}}, kind
    raise DbError("unknown database type.")


def _connect_args(kind):
    if kind == "postgresql":
        return {"connect_timeout": CONNECT_TIMEOUT,
                "options": f"-c statement_timeout={QUERY_TIMEOUT * 1000} -c default_transaction_read_only=on"}
    return {"connect_timeout": CONNECT_TIMEOUT, "read_timeout": QUERY_TIMEOUT}


def _check_host(host, port):
    try:
        apiclient.check_host(host, port)
    except apiclient.ApiError as e:
        raise DbError(str(e)) from None


def _engine(conn):
    from sqlalchemy import create_engine
    from sqlalchemy.exc import NoSuchModuleError

    url, kwargs, kind = _url_and_args(conn)
    try:
        return create_engine(url, poolclass=_null_pool(), **kwargs), kind
    except (ModuleNotFoundError, NoSuchModuleError) as e:
        package = DB_TYPES.get(kind, {}).get("package") or getattr(e, "name", None) or kind
        raise DbError(f"connecting to {DB_TYPES.get(kind, {'label': kind})['label']} needs the "
                      f"{package} package: pip install {package}") from None
    except Exception as e:
        raise DbError(_friendly(e, conn)) from None


def _null_pool():
    from sqlalchemy.pool import NullPool

    return NullPool  # a fresh connection each time: nothing stays open between reruns


def _friendly(error, conn):
    message = str(getattr(error, "orig", None) or error)
    message = re.sub(r"\(Background on this error at:[^)]*\)", "", message)
    message = message.split("\n[SQL:")[0].strip()
    for secret in (conn.password, conn.url):
        if secret and len(secret) >= 4:  # (a very short one would mangle the text)
            message = message.replace(secret, "***")
    # MySQL: (1146, "Table 'shop.nope' doesn't exist") -> Table 'shop.nope' doesn't exist
    message = re.sub(r'^\(\d+, ["\'](.*)["\']\)$', r"\1", message.strip(), flags=re.S)
    lower = message.lower()
    if ("password authentication failed" in lower or "using password" in lower
            or "incorrect username or password" in lower):
        return "the database refused the user name or password."
    if "could not connect" in lower or "connection refused" in lower or "can't connect" in lower or "timeout" in lower:
        return f"couldn't connect to the database: {message.splitlines()[0]}"
    if "does not exist" in lower or "unknown database" in lower:
        return f"not found: {message.splitlines()[0]}"
    if "read-only" in lower or "read only" in lower:
        return "the connection is read-only: this query tried to change data."
    return message.splitlines()[0] if message else type(error).__name__


def _connect(conn):
    engine, kind = _engine(conn)
    try:
        connection = engine.connect()
    except Exception as e:
        engine.dispose()
        raise DbError(_friendly(e, conn)) from None
    if kind in ("mysql", "mariadb"):
        from sqlalchemy import text

        connection.execute(text("SET SESSION TRANSACTION READ ONLY"))
    return engine, connection


def _escape_percent(sql, connection):
    # drivers using "%s" parameters read a lone % (as in LIKE 'a%') as one
    if connection.dialect.paramstyle in ("format", "pyformat"):
        return sql.replace("%", "%%")
    return sql


def list_tables(conn):
    """Table and view names, schema-qualified outside the default schema."""
    from sqlalchemy import inspect as sa_inspect

    engine, connection = _connect(conn)
    try:
        inspector = sa_inspect(connection)
        default = inspector.default_schema_name
        schemas = [conn.schema] if conn.schema else [default]
        if not conn.schema and connection.dialect.name == "postgresql":
            schemas = [s for s in inspector.get_schema_names()
                       if s not in ("information_schema", "pg_catalog", "pg_toast")]
        names = []
        for schema in schemas:
            found = inspector.get_table_names(schema=schema) + inspector.get_view_names(schema=schema)
            names += [name if schema in (None, default) else f"{schema}.{name}" for name in sorted(found)]
        return names
    except DbError:
        raise
    except Exception as e:
        raise DbError(_friendly(e, conn)) from None
    finally:
        connection.close()
        engine.dispose()


def run_query(conn, sql="", table="", limit=DEFAULT_ROW_LIMIT):
    """(DataFrame, truncated) for a table or a read-only query."""
    from sqlalchemy import literal_column, select, table as sa_table

    limit = max(1, min(int(limit), MAX_ROW_LIMIT))
    if sql and sql.strip():
        statement = check_read_only(sql)  # sent as written: no ":name" parameters
    elif table:
        schema, _, name = table.rpartition(".")
        statement = select(literal_column("*")).select_from(sa_table(name, schema=schema or None)).limit(limit + 1)
    else:
        raise DbError("choose a table or write a query.")
    engine, connection = _connect(conn)
    try:
        streaming = connection.execution_options(stream_results=True)
        if isinstance(statement, str):
            result = streaming.exec_driver_sql(_escape_percent(statement, connection))
        else:
            result = streaming.execute(statement)
        columns = unique_names(list(result.keys()))
        rows = result.fetchmany(limit + 1)
        result.close()
    except DbError:
        raise
    except Exception as e:
        raise DbError(_friendly(e, conn)) from None
    finally:
        try:
            connection.rollback()  # never keep anything a query may have done
        except Exception:
            pass
        connection.close()
        engine.dispose()
    truncated = len(rows) > limit
    df = pd.DataFrame([tuple(r) for r in rows[:limit]], columns=columns)
    return normalise(df), truncated
