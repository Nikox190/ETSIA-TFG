from __future__ import annotations

# CLI administrativa para crear, limpiar e inspeccionar el esquema tabular.
# Es el punto de entrada operativo para preparar MySQL.

import argparse
import json
import sys

from database.connection import DatabaseError, connect_tabular_db, table_exists
from database.mysql_schema import SCHEMA_VERSION, create_schema, drop_schema, ensure_schema


USER_TABLES = (
    "lotes",
    "titulaciones",
    "titulaciones_lote",
    "fuentes_scrapeo",
    "itinerarios",
    "itinerarios_lote",
    "asignaturas",
    "asignaturas_lote",
    "asignatura_itinerarios_lote",
    "horarios",
    "horario_fuentes",
    "aulas_curso_turno",
    "aula_curso_turno_fuentes",
    "aulas_itinerario",
    "aula_itinerario_fuentes",
    "examenes",
    "examen_fuentes",
    "calendarios",
    "calendario_cierre_actas",
    "calendario_tfe_plazos",
    "calendario_dias_titulacion",
    "calendario_dias",
    "calendario_num_dias",
)


def create_database_schema(*, drop_existing: bool = False) -> None:
    # La transaccion agrupa DDL y versionado para que el estado quede coherente.
    with connect_tabular_db() as connection:
        create_schema(connection, drop_existing=drop_existing)


def clear_database() -> None:
    with connect_tabular_db() as connection:
        connection.execute("SET FOREIGN_KEY_CHECKS = 0")
        for table in reversed(USER_TABLES):
            if table_exists(connection, table):
                connection.execute(f"TRUNCATE TABLE {table}")
        connection.execute("SET FOREIGN_KEY_CHECKS = 1")
        connection.commit()


def schema_status() -> dict[str, object]:
    with connect_tabular_db() as connection:
        ensure_schema(connection)
        counts = {}
        for table in USER_TABLES:
            if table_exists(connection, table):
                row = connection.execute(f"SELECT COUNT(*) AS total FROM {table}").fetchone()
                counts[table] = int(row["total"])
        return {"schema_version": SCHEMA_VERSION, "tables": counts}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Administra el esquema tabular MySQL.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    create = subparsers.add_parser("create-schema")
    create.add_argument("--drop-existing", action="store_true")
    subparsers.add_parser("drop-schema")
    subparsers.add_parser("clear")
    subparsers.add_parser("status")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        if args.command == "create-schema":
            create_database_schema(drop_existing=args.drop_existing)
            print("Esquema MySQL creado correctamente.")
        elif args.command == "drop-schema":
            with connect_tabular_db() as connection:
                drop_schema(connection)
            print("Esquema MySQL eliminado.")
        elif args.command == "clear":
            clear_database()
            print("Base tabular MySQL vaciada.")
        elif args.command == "status":
            print(json.dumps(schema_status(), ensure_ascii=False, indent=2))
    except DatabaseError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
