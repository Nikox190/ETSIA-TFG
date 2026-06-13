from __future__ import annotations

# Readiness de la base tabular para backend y comprobaciones locales.
# Es una comprobacion deliberadamente pequena: valida conexion y tablas base
# suficientes para que el RAG tabular pueda operar, sin recorrer todo el esquema.

from database.connection import DatabaseError, connect_tabular_db, table_exists
from tabular.models import HealthCheck


REQUIRED_TABLES = ("lotes", "titulaciones", "asignaturas", "fuentes_scrapeo")


def check_tabular_health() -> HealthCheck:
    # Cada check aisla una dependencia minima esperada por la API.
    checks: dict[str, object] = {"connection": False, "tables": {}}
    try:
        with connect_tabular_db() as connection:
            # Primero se comprueba que MySQL responde; despues que existen
            # las tablas que anclan lotes, catalogo y trazabilidad de fuentes.
            connection.execute("SELECT 1 AS ok").fetchone()
            checks["connection"] = True
            table_checks = {table: table_exists(connection, table) for table in REQUIRED_TABLES}
            checks["tables"] = table_checks
            return HealthCheck(ok=all(table_checks.values()), checks=checks)
    except DatabaseError as exc:
        checks["error"] = str(exc)
        return HealthCheck(ok=False, checks=checks)
