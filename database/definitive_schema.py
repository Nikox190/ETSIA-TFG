from __future__ import annotations

# Alias de compatibilidad para el esquema definitivo MySQL.
# Expone nombres antiguos usados por scripts o pruebas.

from database.mysql_schema import SCHEMA_VERSION, create_schema as create_definitive_tables, drop_schema


__all__ = ["SCHEMA_VERSION", "create_definitive_tables", "drop_schema"]
