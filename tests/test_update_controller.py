from __future__ import annotations

import json
# Pruebas del controlador de actualizaciones, scheduling y estado.
import contextlib
import io
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from automation.update_controller.cli import parse_args
from automation.update_controller.config import ConfigError, config_fingerprint, config_from_dict, load_config
from automation.update_controller.lock import ExecutionLock
from automation.update_controller.runner import BranchResult, aggregate_status, run
from automation.update_controller.schedule import should_run
from automation.update_controller.state import UpdateState, load_state, write_state


class UpdateControllerCliTests(unittest.TestCase):
    def test_cli_defaults_and_public_flags(self) -> None:
        args = parse_args([])
        self.assertEqual(args.config, Path("config/update.toml"))
        self.assertFalse(args.dry_run)
        self.assertFalse(args.force)
        self.assertFalse(args.cleanup_only)
        self.assertFalse(args.skip_cleanup)

        args = parse_args(["--config", "x.toml", "--dry-run", "--force", "--cleanup-only", "--skip-cleanup"])
        self.assertEqual(args.config, Path("x.toml"))
        self.assertTrue(args.dry_run)
        self.assertTrue(args.force)
        self.assertTrue(args.cleanup_only)
        self.assertTrue(args.skip_cleanup)

    def test_legacy_flags_are_rejected(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parse_args(["--interval-seconds", "3600"])

    def test_module_help_shows_only_public_flags(self) -> None:
        completed = subprocess.run(
            [sys.executable, "-m", "automation.update_controller", "--help"],
            check=True,
            capture_output=True,
            text=True,
        )
        help_text = completed.stdout
        for flag in ("--config", "--dry-run", "--force", "--cleanup-only", "--skip-cleanup"):
            self.assertIn(flag, help_text)
        for legacy_flag in ("--interval-seconds", "--with-semantic", "--skip-tabular", "--db", "--timeout"):
            self.assertNotIn(legacy_flag, help_text)


class UpdateControllerConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.config_path = self.root / "config" / "update.toml"
        self.config_path.parent.mkdir()

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def _raw(self) -> dict:
        return {
            "schedule": {"timezone": "Europe/Madrid", "interval_seconds": 60},
            "pipelines": {"tabular": True, "semantic": False},
            "paths": {"state_path": "../state.json"},
        }

    def test_config_from_dict_resolves_paths_relative_to_toml(self) -> None:
        config = config_from_dict(self._raw(), config_path=self.config_path)
        self.assertEqual(config.paths.state_path, self.root / "state.json")

    def test_load_config_from_toml_and_fingerprint(self) -> None:
        self.config_path.write_text(
            """
[schedule]
timezone = "Europe/Madrid"
interval_seconds = 60

[pipelines]
tabular = true
semantic = false

[paths]
state_path = "../state.json"
""",
            encoding="utf-8",
        )
        first = load_config(self.config_path)
        second = load_config(self.config_path)
        self.assertEqual(config_fingerprint(first), config_fingerprint(second))

    def test_validation_rejects_no_pipeline(self) -> None:
        self.config_path.write_text(
            """
[pipelines]
tabular = false
semantic = false
""",
            encoding="utf-8",
        )
        with self.assertRaises(ConfigError):
            load_config(self.config_path)


class UpdateControllerStateAndScheduleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def test_state_absent_and_roundtrip(self) -> None:
        state_path = self.root / "state.json"
        self.assertIsNone(load_state(state_path).last_status)
        state = UpdateState(last_run_id="r1", last_finished_at=datetime(2026, 5, 8, tzinfo=timezone.utc), last_status="ok")
        write_state(state_path, state)
        loaded = load_state(state_path)
        self.assertEqual(loaded.last_run_id, "r1")
        self.assertEqual(loaded.last_status, "ok")

    def test_old_or_incomplete_state_is_ignored(self) -> None:
        state_path = self.root / "state.json"
        state_path.write_text(json.dumps({"version": 0, "last_status": "ok"}), encoding="utf-8")
        self.assertIsNone(load_state(state_path).last_status)

    def test_schedule_interval_due_and_not_due(self) -> None:
        config = config_from_dict(
            {"schedule": {"timezone": "Europe/Madrid", "interval_seconds": 3600}, "pipelines": {"tabular": True}},
            config_path=self.root / "update.toml",
        )
        now = datetime(2026, 5, 8, 10, 0, tzinfo=timezone.utc)
        state = UpdateState(last_finished_at=now - timedelta(minutes=30))
        self.assertFalse(should_run(config.schedule, state, now).run)
        state = UpdateState(last_finished_at=now - timedelta(hours=2))
        self.assertTrue(should_run(config.schedule, state, now).run)

    def test_schedule_annual_occurrence_is_not_reconsumed(self) -> None:
        config = config_from_dict(
            {
                "schedule": {
                    "timezone": "Europe/Madrid",
                    "interval_seconds": 999999,
                    "annual": [{"id": "june", "month": 6, "day": 1, "hour": 4, "minute": 0}],
                },
                "pipelines": {"tabular": True},
            },
            config_path=self.root / "update.toml",
        )
        now = datetime(2026, 6, 1, 3, 0, tzinfo=timezone.utc)
        decision = should_run(config.schedule, UpdateState(last_finished_at=now), now)
        self.assertTrue(decision.run)
        fired_state = UpdateState(last_finished_at=now, annual_occurrences_fired=tuple(item.key for item in decision.due_occurrences))
        self.assertFalse(should_run(config.schedule, fired_state, now).run)

    def test_force_runs(self) -> None:
        config = config_from_dict({"schedule": {"interval_seconds": 999999}, "pipelines": {"tabular": True}}, config_path=self.root / "update.toml")
        now = datetime(2026, 5, 8, tzinfo=timezone.utc)
        self.assertTrue(should_run(config.schedule, UpdateState(last_finished_at=now), now, force=True).run)


class UpdateControllerLockTests(unittest.TestCase):
    def test_lock_is_exclusive_and_released(self) -> None:
        root = Path(tempfile.mkdtemp())
        try:
            path = root / "update.lock"
            first = ExecutionLock(path)
            second = ExecutionLock(path)
            self.assertTrue(first.acquire())
            self.assertFalse(second.acquire())
            first.release()
            self.assertTrue(second.acquire())
            second.release()
        finally:
            shutil.rmtree(root, ignore_errors=True)


class UpdateControllerRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.config_path = self.root / "config" / "update.toml"
        self.config_path.parent.mkdir()
        self.config_path.write_text(
            """
[schedule]
timezone = "Europe/Madrid"
interval_seconds = 3600

[pipelines]
tabular = true
semantic = false

[cleanup]
enabled = false

[paths]
state_path = "../data/update_state.json"
log_path = "../logs/update_controller.log"
lock_path = "../data/update_controller.lock"
run_log_root = "../data/update_runs"
tabular_tmp_root = "../u/tabular"
tabular_archive_root = "../data/raw"
backup_root = "../backups/update_controller"
semantic_root = "../data/guias_docentes"
semantic_tmp_root = "../u/semantic"
vector_db_root = "../data/vector_db/chroma"
""",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def test_runner_skipped_schedule(self) -> None:
        config = load_config(self.config_path)
        write_state(config.paths.state_path, UpdateState(last_finished_at=datetime.now(timezone.utc), last_status="ok"))
        result = run(parse_args(["--config", str(self.config_path)]))
        self.assertEqual(result.status, "skipped_schedule")

    def test_runner_dry_run_does_not_write_operational_state(self) -> None:
        with patch("automation.update_controller.runner._run_branches") as branches:
            branches.return_value = {"tabular": BranchResult(True, "ok"), "semantic": BranchResult(False, "disabled")}
            result = run(parse_args(["--config", str(self.config_path), "--force", "--dry-run"]))
        self.assertEqual(result.status, "ok")
        self.assertFalse((self.root / "data" / "update_state.json").exists())

    def test_runner_writes_state_and_run_detail_for_real_run(self) -> None:
        with patch("automation.update_controller.runner._run_branches") as branches:
            branches.return_value = {"tabular": BranchResult(True, "ok"), "semantic": BranchResult(False, "disabled")}
            result = run(parse_args(["--config", str(self.config_path), "--force"]))
        self.assertEqual(result.status, "ok")
        state = load_state(self.root / "data" / "update_state.json")
        self.assertEqual(state.last_status, "ok")
        self.assertTrue((self.root / "data" / "update_runs" / f"{result.run_id}.json").exists())

    def test_runner_cleanup_only_writes_compact_state(self) -> None:
        result = run(parse_args(["--config", str(self.config_path), "--cleanup-only"]))
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.reasons, ("cleanup_only",))
        state = load_state(self.root / "data" / "update_state.json")
        self.assertEqual(state.last_status, "ok")
        self.assertEqual(state.branch_status, {})

    def test_safe_e2e_with_temp_toml_and_mocked_branches(self) -> None:
        with patch("automation.update_controller.runner._run_branches") as branches:
            branches.return_value = {
                "tabular": BranchResult(True, "ok", updated=True, reason="fixture_update"),
                "semantic": BranchResult(False, "disabled", reason="semantic_disabled"),
            }
            result = run(parse_args(["--config", str(self.config_path), "--force", "--skip-cleanup"]))

        self.assertEqual(result.status, "ok")
        self.assertFalse((self.root / "data" / "update_controller.lock").exists())
        state = load_state(self.root / "data" / "update_state.json")
        self.assertEqual(state.branch_status, {"tabular": "ok", "semantic": "disabled"})
        detail_path = self.root / "data" / "update_runs" / f"{result.run_id}.json"
        detail = json.loads(detail_path.read_text(encoding="utf-8"))
        self.assertEqual(detail["branches"]["tabular"]["reason"], "fixture_update")

    def test_runner_skipped_locked(self) -> None:
        config = load_config(self.config_path)
        lock = ExecutionLock(config.paths.lock_path)
        self.assertTrue(lock.acquire())
        try:
            result = run(parse_args(["--config", str(self.config_path), "--force"]))
        finally:
            lock.release()
        self.assertEqual(result.status, "skipped_locked")

    def test_aggregate_status(self) -> None:
        self.assertEqual(aggregate_status({"a": BranchResult(True, "ok"), "b": BranchResult(True, "ok")}), "ok")
        self.assertEqual(aggregate_status({"a": BranchResult(True, "ok"), "b": BranchResult(True, "failed")}), "partial")
        self.assertEqual(aggregate_status({"a": BranchResult(True, "failed"), "b": BranchResult(False, "disabled")}), "failed")


if __name__ == "__main__":
    unittest.main()
