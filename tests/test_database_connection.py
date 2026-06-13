from __future__ import annotations

# Pruebas de adaptadores y traduccion SQL de la capa de conexion MySQL.

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from database.connection import (
    DatabaseError,
    RowDict,
    load_mysql_env_file,
    load_tabular_db_config,
    translate_sql,
)


class DatabaseConnectionTests(unittest.TestCase):
    def test_translate_sql_converts_legacy_placeholders_without_touching_literals(self) -> None:
        sql = "SELECT '?' AS literal, col FROM tabla WHERE a = ? AND b = ? LIMIT ?"
        self.assertEqual(
            translate_sql(sql),
            "SELECT '?' AS literal, col FROM tabla WHERE a = %s AND b = %s LIMIT %s",
        )

    def test_translate_sql_converts_mysql_compatible_function_names(self) -> None:
        sql = "SELECT substr(nombre, 1, ?) FROM titulaciones WHERE id = ?"
        self.assertEqual(
            translate_sql(sql),
            "SELECT SUBSTRING(nombre, 1, %s) FROM titulaciones WHERE id = %s",
        )

    def test_row_dict_supports_name_and_index_access(self) -> None:
        row = RowDict({"id": 7, "name": "x"})
        self.assertEqual(row["id"], 7)
        self.assertEqual(row[0], 7)
        self.assertEqual(dict(row), {"id": 7, "name": "x"})

    def test_missing_mysql_environment_fails_clearly(self) -> None:
        with patch.dict(os.environ, {}, clear=True), patch("database.connection.DEFAULT_MYSQL_ENV_PATH", Path("missing_mysql_env.bat")):
            with self.assertRaises(DatabaseError):
                load_tabular_db_config()

    def test_load_tabular_config_reads_local_mysql_env_bat(self) -> None:
        with TemporaryDirectory() as tmp:
            env_path = Path(tmp) / "mysql_env.bat"
            env_path.write_text(
                "\n".join(
                    [
                        "@echo off",
                        "rem local config",
                        'set "MYSQL_HOST=127.0.0.1"',
                        'set "MYSQL_PORT=3307"',
                        'set "MYSQL_USER=etsia_app"',
                        'set "MYSQL_PASSWORD=secret"',
                        'set "MYSQL_DATABASE=etsia_tabular"',
                        'set "MYSQL_CHARSET=utf8mb4"',
                    ]
                ),
                encoding="utf-8",
            )

            with patch.dict(os.environ, {}, clear=True), patch("database.connection.DEFAULT_MYSQL_ENV_PATH", env_path):
                config = load_tabular_db_config()

        self.assertEqual(config.host, "127.0.0.1")
        self.assertEqual(config.port, 3307)
        self.assertEqual(config.user, "etsia_app")
        self.assertEqual(config.password, "secret")
        self.assertEqual(config.database, "etsia_tabular")
        self.assertEqual(config.charset, "utf8mb4")

    def test_mysql_env_file_does_not_override_existing_environment(self) -> None:
        with TemporaryDirectory() as tmp:
            env_path = Path(tmp) / "mysql_env.bat"
            env_path.write_text(
                "\n".join(
                    [
                        'set "MYSQL_HOST=file-host"',
                        'set "MYSQL_USER=file-user"',
                        'set "MYSQL_PASSWORD=file-password"',
                        'set "MYSQL_DATABASE=file-db"',
                    ]
                ),
                encoding="utf-8",
            )

            with patch.dict(os.environ, {"MYSQL_HOST": "env-host"}, clear=True):
                load_mysql_env_file(env_path)
                self.assertEqual(os.environ["MYSQL_HOST"], "env-host")
                self.assertEqual(os.environ["MYSQL_USER"], "file-user")


if __name__ == "__main__":
    unittest.main()
