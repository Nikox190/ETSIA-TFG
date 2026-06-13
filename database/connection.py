from __future__ import annotations

# Capa fina de conexion MySQL usada por repositorios y cargadores tabulares.
# Centraliza variables MYSQL_*, adaptadores de cursor y traduccion SQL.

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from project_paths import PROJECT_ROOT


DEFAULT_MYSQL_ENV_PATH = PROJECT_ROOT / "config" / "mysql_env.bat"
MYSQL_ENV_KEYS = (
    "MYSQL_HOST",
    "MYSQL_PORT",
    "MYSQL_USER",
    "MYSQL_PASSWORD",
    "MYSQL_DATABASE",
    "MYSQL_CHARSET",
)


class DatabaseError(RuntimeError):
    pass


@dataclass(frozen=True)
class TabularDbConfig:
    host: str
    port: int
    user: str
    password: str
    database: str
    charset: str = "utf8mb4"

    @property
    def url(self) -> str:
        return f"mysql+pymysql://{self.user}:***@{self.host}:{self.port}/{self.database}?charset={self.charset}"


class RowDict(dict):
    # Mantiene compatibilidad con codigo que espera acceso por indice
    # y con codigo nuevo que usa nombres de columna.
    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, int):
            return list(self.values())[key]
        return super().__getitem__(key)

    def __iter__(self) -> Iterator:
        return super().__iter__()


class CursorAdapter:
    def __init__(self, cursor) -> None:
        self._cursor = cursor

    @property
    def lastrowid(self) -> int | None:
        return self._cursor.lastrowid

    @property
    def rowcount(self) -> int:
        return self._cursor.rowcount

    def fetchone(self) -> RowDict | None:
        row = self._cursor.fetchone()
        return _row_dict(row)

    def fetchall(self) -> list[RowDict]:
        return [_row_dict(row) for row in self._cursor.fetchall()]


class ConnectionAdapter:
    def __init__(self, raw_connection) -> None:
        self.raw_connection = raw_connection

    def execute(self, sql: str, params: Sequence[Any] | Mapping[str, Any] | None = None) -> CursorAdapter:
        cursor = self.raw_connection.cursor()
        cursor.execute(translate_sql(sql), params)
        return CursorAdapter(cursor)

    def executemany(self, sql: str, rows: Iterable[Sequence[Any] | Mapping[str, Any]]) -> CursorAdapter:
        cursor = self.raw_connection.cursor()
        cursor.executemany(translate_sql(sql), rows)
        return CursorAdapter(cursor)

    def commit(self) -> None:
        self.raw_connection.commit()

    def rollback(self) -> None:
        self.raw_connection.rollback()

    def close(self) -> None:
        self.raw_connection.close()

    def begin(self) -> None:
        self.execute("START TRANSACTION")

    def __enter__(self) -> "ConnectionAdapter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def load_tabular_db_config() -> TabularDbConfig:
    load_mysql_env_file(DEFAULT_MYSQL_ENV_PATH)
    missing = [
        name
        for name in ("MYSQL_HOST", "MYSQL_USER", "MYSQL_PASSWORD", "MYSQL_DATABASE")
        if name not in os.environ
    ]
    if missing:
        raise DatabaseError(
            "Configuracion MySQL incompleta. Faltan variables: " + ", ".join(missing)
        )
    try:
        port = int(os.environ.get("MYSQL_PORT", "3306"))
    except ValueError as exc:
        raise DatabaseError("MYSQL_PORT debe ser un entero.") from exc
    return TabularDbConfig(
        host=os.environ["MYSQL_HOST"],
        port=port,
        user=os.environ["MYSQL_USER"],
        password=os.environ["MYSQL_PASSWORD"],
        database=os.environ["MYSQL_DATABASE"],
        charset=os.environ.get("MYSQL_CHARSET", "utf8mb4"),
    )


def load_mysql_env_file(path: Path = DEFAULT_MYSQL_ENV_PATH) -> None:
    # Permite ejecutar CLI/evaluaciones sin pasar por los .bat lanzadores.
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        assignment = _parse_bat_set_assignment(raw_line)
        if assignment is None:
            continue
        name, value = assignment
        if name in MYSQL_ENV_KEYS and name not in os.environ:
            os.environ[name] = value


def _parse_bat_set_assignment(line: str) -> tuple[str, str] | None:
    stripped = line.strip()
    if not stripped or stripped.startswith("::"):
        return None
    lowered = stripped.lower()
    if lowered.startswith("rem ") or lowered in {"rem", "@echo off", "echo off"}:
        return None
    if not lowered.startswith("set "):
        return None
    assignment = stripped[4:].strip()
    if assignment.startswith('"') and assignment.endswith('"') and len(assignment) >= 2:
        assignment = assignment[1:-1]
    if "=" not in assignment:
        return None
    name, value = assignment.split("=", 1)
    name = name.strip()
    if not name:
        return None
    return name, value


def connect_tabular_db(config: TabularDbConfig | None = None) -> ConnectionAdapter:
    config = config or load_tabular_db_config()
    try:
        import pymysql
        from pymysql.cursors import DictCursor
    except ModuleNotFoundError as exc:
        raise DatabaseError("Falta PyMySQL. Instala dependencias con requirements.txt.") from exc
    try:
        raw = pymysql.connect(
            host=config.host,
            port=config.port,
            user=config.user,
            password=config.password,
            database=config.database,
            charset=config.charset,
            autocommit=False,
            cursorclass=DictCursor,
        )
    except Exception as exc:  # pragma: no cover - driver-specific
        raise DatabaseError(f"No se pudo conectar a MySQL: {exc}") from exc
    return ConnectionAdapter(raw)


def execute_one(connection: ConnectionAdapter, sql: str, params: Sequence[Any] | None = None) -> RowDict | None:
    return connection.execute(sql, params).fetchone()


def execute_all(connection: ConnectionAdapter, sql: str, params: Sequence[Any] | None = None) -> list[RowDict]:
    return connection.execute(sql, params).fetchall()


def table_exists(connection: ConnectionAdapter, table_name: str) -> bool:
    row = connection.execute(
        """
        SELECT 1 AS found
        FROM information_schema.tables
        WHERE table_schema = DATABASE()
          AND table_name = %s
        LIMIT 1
        """,
        (table_name,),
    ).fetchone()
    return row is not None


def get_schema_version(connection: ConnectionAdapter) -> int:
    if not table_exists(connection, "schema_migrations"):
        return 0
    row = connection.execute("SELECT MAX(version) AS version FROM schema_migrations").fetchone()
    return int((row or {}).get("version") or 0)


def set_schema_version(connection: ConnectionAdapter, version: int) -> None:
    connection.execute(
        "INSERT IGNORE INTO schema_migrations(version) VALUES (%s)",
        (version,),
    )


def last_insert_id(cursor: CursorAdapter) -> int:
    value = cursor.lastrowid
    if value is None:
        raise DatabaseError("El cursor no expone lastrowid.")
    return int(value)


def translate_sql(sql: str) -> str:
    # Algunos modulos aun emiten SQL estilo sqlite; aqui se adapta a PyMySQL.
    translated = _replace_qmark_placeholders(sql)
    translated = re.sub(r"\bsubstr\s*\(", "SUBSTRING(", translated, flags=re.IGNORECASE)
    return translated


def _replace_qmark_placeholders(sql: str) -> str:
    result: list[str] = []
    in_single = False
    in_double = False
    index = 0
    while index < len(sql):
        char = sql[index]
        if char == "'" and not in_double:
            in_single = not in_single
            result.append(char)
        elif char == '"' and not in_single:
            in_double = not in_double
            result.append(char)
        elif char == "?" and not in_single and not in_double:
            result.append("%s")
        else:
            result.append(char)
        index += 1
    return "".join(result)


def _row_dict(row: Any) -> RowDict | None:
    if row is None:
        return None
    if isinstance(row, RowDict):
        return row
    if isinstance(row, dict):
        return RowDict(row)
    raise DatabaseError(f"Tipo de fila no soportado: {type(row)!r}")
