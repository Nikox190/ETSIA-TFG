from __future__ import annotations

# Wrapper historico para crear/recrear el esquema tabular.
# La logica vigente vive en database.mysql_admin.

from database.mysql_admin import create_database_schema


def create_database() -> None:
    create_database_schema(drop_existing=False)


if __name__ == "__main__":
    create_database()
