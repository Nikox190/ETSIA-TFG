from __future__ import annotations

# Pruebas de la rama tabular del controlador y reemplazo transaccional.

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from automation.update_controller.tabular import (
    create_mysql_dump,
    diff_lote_against_db,
    process_year,
    replace_course_transactionally,
    resolve_id_cal,
)
from database.connection import RowDict, TabularDbConfig


class _LoteRepo:
    def __init__(self, connection) -> None:
        self.connection = connection

    def latest_for_year(self, year: int):
        return self.connection.latest

    def delete_course_lotes(self, year: int) -> int:
        self.connection.deleted = year
        return 1


class _SourceRepo:
    def __init__(self, connection) -> None:
        self.connection = connection

    def fingerprint_counter_from_db(self, lote_id: int):
        return self.connection.old_counter


class _Connection:
    def __init__(self) -> None:
        self.latest = RowDict({"id": 7, "id_cal_param": 51})
        self.old_counter = {}
        self.committed = False
        self.rolled_back = False
        self.deleted = None

    def begin(self) -> None:
        pass

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True

    def execute(self, *_args, **_kwargs):
        return Mock(fetchone=lambda: RowDict({"total": 1}))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return None


class UpdateControllerTabularMysqlTests(unittest.TestCase):
    def test_resolve_id_cal_reads_mysql_lote(self) -> None:
        connection = _Connection()
        with patch("automation.update_controller.tabular.connect_tabular_db", return_value=connection), patch(
            "automation.update_controller.tabular.LoteRepository",
            _LoteRepo,
        ):
            value = resolve_id_cal(2025, Mock(id_cal=None, default_id_cal=99))

        self.assertEqual(value, 51)

    def test_backup_requires_mysqldump(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch("automation.update_controller.tabular.shutil.which", return_value=None):
            with self.assertRaises(RuntimeError):
                create_mysql_dump(Path(tmp), run_id="r1", year=2025)

    def test_replace_rolls_back_when_loader_fails(self) -> None:
        connection = _Connection()
        with tempfile.TemporaryDirectory() as tmp, patch("automation.update_controller.tabular.create_mysql_dump", return_value=Path(tmp) / "b.sql"), patch(
            "automation.update_controller.tabular.connect_tabular_db",
            return_value=connection,
        ), patch("automation.update_controller.tabular.LoteRepository", _LoteRepo), patch(
            "automation.update_controller.tabular.load_lote",
            side_effect=RuntimeError("boom"),
        ):
            result = replace_course_transactionally(
                lote_path=Path(tmp),
                year=2025,
                run_id="r1",
                backup_root=Path(tmp),
                allow_without_backup=False,
            )

        self.assertEqual(result["status"], "failed")
        self.assertTrue(connection.rolled_back)
        self.assertFalse(connection.committed)

    def test_mysql_dump_uses_mysql_environment_without_password_argument(self) -> None:
        cfg = TabularDbConfig(
            host="127.0.0.1",
            port=3306,
            user="u",
            password="secret",
            database="d",
        )
        with tempfile.TemporaryDirectory() as tmp, patch("automation.update_controller.tabular.shutil.which", return_value="mysqldump"), patch(
            "automation.update_controller.tabular.load_tabular_db_config",
            return_value=cfg,
        ), patch("automation.update_controller.tabular.subprocess.run") as run:
            path = create_mysql_dump(Path(tmp), run_id="r1", year=2025)

        self.assertTrue(str(path).endswith(".sql"))
        args = run.call_args.args[0]
        self.assertNotIn("secret", args)
        self.assertEqual(run.call_args.kwargs["env"]["MYSQL_PWD"], "secret")

    def test_process_year_dry_run_does_not_scrape(self) -> None:
        connection = _Connection()
        config = Mock()
        config.tabular = Mock(id_cal=None, default_id_cal=99)
        with patch("automation.update_controller.tabular.connect_tabular_db", return_value=connection), patch(
            "automation.update_controller.tabular.LoteRepository",
            _LoteRepo,
        ), patch("automation.update_controller.tabular.scrape_year") as scrape:
            result = process_year(config, 2025, run_id="r1", dry_run=True)

        scrape.assert_not_called()
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["reason"], "dry_run_would_scrape")
        self.assertEqual(result["id_cal"], 51)


if __name__ == "__main__":
    unittest.main()
