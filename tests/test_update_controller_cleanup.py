from __future__ import annotations

# Pruebas de limpieza de backups, temporales y corpus huerfanos.

import json
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path

from automation.update_controller.cleanup import run_cleanup
from automation.update_controller.config import CleanupConfig, PathsConfig


class UpdateControllerCleanupTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def _paths(self) -> PathsConfig:
        return PathsConfig(
            state_path=self.root / "data" / "update_state.json",
            log_path=self.root / "logs" / "update_controller.log",
            lock_path=self.root / "data" / "update_controller.lock",
            run_log_root=self.root / "data" / "update_runs",
            tabular_tmp_root=self.root / "u" / "tabular",
            tabular_archive_root=self.root / "data" / "raw",
            backup_root=self.root / "backups" / "update_controller",
            semantic_root=self.root / "data" / "guias_docentes",
            semantic_tmp_root=self.root / "u" / "semantic",
            vector_db_root=self.root / "data" / "vector_db" / "chroma",
        )

    def test_cleanup_removes_old_backups_temporals_and_orphaned_corpus(self) -> None:
        paths = self._paths()
        now = time.time()
        old_timestamp = now - 10 * 86400

        recent_backup = paths.backup_root / "recent"
        old_backup = paths.backup_root / "old"
        old_backup.mkdir(parents=True)
        recent_backup.mkdir(parents=True)
        (old_backup / "payload.txt").write_text("old", encoding="utf-8")
        (recent_backup / "payload.txt").write_text("recent", encoding="utf-8")
        os.utime(old_backup, (old_timestamp, old_timestamp))
        os.utime(old_backup / "payload.txt", (old_timestamp, old_timestamp))

        old_temp = paths.tabular_tmp_root / "lote_old"
        old_temp.mkdir(parents=True)
        (old_temp / "tmp.txt").write_text("tmp", encoding="utf-8")
        os.utime(old_temp, (now - 10 * 3600, now - 10 * 3600))

        kept_course = paths.semantic_root / "courses" / "2025-2026"
        orphan_course = paths.semantic_root / "courses" / "2024-2025"
        kept_course.mkdir(parents=True)
        orphan_course.mkdir(parents=True)
        (paths.semantic_root / "manifest.json").write_text(
            json.dumps({"courses": [{"course": "2025-2026"}]}),
            encoding="utf-8",
        )

        result = run_cleanup(
            CleanupConfig(
                enabled=True,
                backup_keep_last=1,
                backup_min_age_days=7,
                temporal_max_age_hours=1,
                orphaned_semantic_corpus=True,
            ),
            paths,
        )

        self.assertEqual(result.status, "ok")
        self.assertGreaterEqual(result.deleted_count, 3)
        self.assertFalse(old_backup.exists())
        self.assertTrue(recent_backup.exists())
        self.assertFalse(old_temp.exists())
        self.assertTrue(kept_course.exists())
        self.assertFalse(orphan_course.exists())

    def test_cleanup_disabled_is_observational(self) -> None:
        paths = self._paths()
        old_temp = paths.tabular_tmp_root / "lote_old"
        old_temp.mkdir(parents=True)
        result = run_cleanup(CleanupConfig(enabled=False), paths)
        self.assertEqual(result.status, "disabled")
        self.assertTrue(old_temp.exists())


if __name__ == "__main__":
    unittest.main()
