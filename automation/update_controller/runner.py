from __future__ import annotations

# Orquestador principal de actualizaciones: lock, calendario, cleanup,
# ramas tabular/semantica, estado y logs de ejecucion.
# Este modulo no conoce los detalles internos de scraping/carga: coordina fases,
# decide estados finales y deja evidencia durable de cada intento de actualizacion.

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .cleanup import run_cleanup
from .config import config_fingerprint, load_config
from .lock import ExecutionLock
from .schedule import SchedulingDecision, should_run
from .state import UpdateState, build_finished_state, load_state, write_state

if TYPE_CHECKING:
    from .cli import CliArgs


LOGGER = logging.getLogger(__name__)
FINAL_STATUSES = {"ok", "partial", "failed", "skipped_schedule", "skipped_locked"}


@dataclass(frozen=True)
class BranchResult:
    # Resultado normalizado de una rama concreta (tabular o semantica).
    # Permite agregar estados sin mezclar payloads especificos de cada pipeline.
    enabled: bool
    status: str
    updated: bool = False
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RunResult:
    # Resultado publico de una ejecucion completa; es lo que imprime la CLI y lo
    # que se guarda en data/update_runs para auditoria posterior.
    run_id: str
    status: str
    started_at: str
    finished_at: str
    dry_run: bool
    reasons: tuple[str, ...] = ()
    due_occurrences: tuple[str, ...] = ()
    branches: dict[str, BranchResult] = field(default_factory=dict)
    cleanup: dict[str, Any] | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "dry_run": self.dry_run,
            "reasons": list(self.reasons),
            "due_occurrences": list(self.due_occurrences),
            "branches": {key: value.to_dict() for key, value in self.branches.items()},
            "cleanup": self.cleanup,
            "error": self.error,
        }


def run(args: CliArgs) -> RunResult:
    # Flujo principal: cargar config, configurar logs, leer estado, adquirir lock
    # y ejecutar solo si el scheduler o los flags manuales lo permiten.
    config = load_config(args.config)
    setup_file_logging(config.paths.log_path, config.execution.log_level)
    state = load_state(config.paths.state_path)
    fingerprint = config_fingerprint(config)
    started = datetime.now(timezone.utc)
    run_id = started.strftime("update_%Y%m%d_%H%M%S")
    lock = ExecutionLock(config.paths.lock_path)

    if not lock.acquire():
        # Otro proceso esta actualizando; se registra como skip sin tocar estado operativo.
        result = _result(
            run_id=run_id,
            started=started,
            status="skipped_locked",
            dry_run=args.dry_run,
            reasons=("lock_active",),
        )
        if not args.dry_run:
            _persist_run_detail(config.paths.run_log_root, result)
        return result

    try:
        decision = should_run(config.schedule, state, started, force=args.force)
        if not args.cleanup_only and not decision.run:
            # No se consume ninguna ocurrencia ni se actualiza estado operacional
            # porque el controlador no hizo trabajo real.
            result = _result(
                run_id=run_id,
                started=started,
                status="skipped_schedule",
                dry_run=args.dry_run,
                reasons=decision.reasons,
            )
            if not args.dry_run:
                _persist_run_detail(config.paths.run_log_root, result)
            return result

        cleanup_payload = None
        if args.cleanup_only or (config.cleanup.enabled and not args.skip_cleanup):
            # En dry-run se reporta que la limpieza se omitiria; no se borran ficheros.
            cleanup_payload = run_cleanup(config.cleanup, config.paths).to_dict() if not args.dry_run else {"status": "dry_run_skipped"}

        if args.cleanup_only:
            # Modo mantenimiento: ejecuta limpieza y finaliza sin lanzar pipelines.
            result = _result(
                run_id=run_id,
                started=started,
                status="ok",
                dry_run=args.dry_run,
                reasons=("cleanup_only",),
                cleanup=cleanup_payload,
            )
            _finalize_state(config, state, result, args, decision, fingerprint, write_operational=not args.dry_run)
            return result

        branches = _run_branches(config, run_id, args.dry_run)
        # El estado global se deriva del resultado de las ramas habilitadas.
        status = aggregate_status(branches)
        result = _result(
            run_id=run_id,
            started=started,
            status=status,
            dry_run=args.dry_run,
            reasons=decision.reasons,
            due_occurrences=tuple(item.key for item in decision.due_occurrences),
            branches=branches,
            cleanup=cleanup_payload,
        )
        _finalize_state(config, state, result, args, decision, fingerprint, write_operational=not args.dry_run)
        return result
    except Exception as exc:
        # Cualquier excepcion no controlada se transforma en RunResult fallido y,
        # si no es dry-run, se persiste para que la siguiente ejecucion tenga estado.
        LOGGER.exception("Fallo ejecutando actualizacion %s.", run_id)
        result = _result(
            run_id=run_id,
            started=started,
            status="failed",
            dry_run=args.dry_run,
            reasons=("exception",),
            error=str(exc),
        )
        if not args.dry_run:
            _persist_run_detail(config.paths.run_log_root, result)
            failed_state = build_finished_state(
                state,
                run_id=run_id,
                started_at=started,
                finished_at=datetime.fromisoformat(result.finished_at),
                status="failed",
                branch_status={},
                consumed_occurrences=(),
                config_path=config.config_path,
                config_fingerprint=fingerprint,
            )
            write_state(config.paths.state_path, failed_state)
        return result
    finally:
        # El lock se libera siempre, incluso si scheduling, cleanup o pipelines fallan.
        lock.release()


def _run_branches(config, run_id: str, dry_run: bool) -> dict[str, BranchResult]:
    # Imports diferidos para evitar ciclos: tabular/semantic importan BranchResult.
    from .semantic import run_semantic
    from .tabular import run_tabular

    return {
        "tabular": run_tabular(config, run_id=run_id, dry_run=dry_run),
        "semantic": run_semantic(config, run_id=run_id, dry_run=dry_run),
    }


def aggregate_status(branches: dict[str, BranchResult]) -> str:
    # Agregacion conservadora: basta una rama OK para partial; todas deben estar OK
    # para considerar la ejecucion completa como correcta.
    enabled = [branch for branch in branches.values() if branch.enabled]
    if not enabled:
        return "failed"
    if all(branch.status == "ok" for branch in enabled):
        return "ok"
    if any(branch.status == "ok" for branch in enabled):
        return "partial"
    return "failed"


def _finalize_state(
    config,
    previous_state: UpdateState,
    result: RunResult,
    args: CliArgs,
    decision: SchedulingDecision,
    fingerprint: str,
    *,
    write_operational: bool,
) -> None:
    # Persistir estado es una fase separada para respetar dry-run y centralizar
    # como se consumen ocurrencias anuales despues de una ejecucion.
    if not write_operational:
        return
    _persist_run_detail(config.paths.run_log_root, result)
    consumed = tuple(item.key for item in decision.due_occurrences)
    branch_status = {key: value.status for key, value in result.branches.items()}
    next_state = build_finished_state(
        previous_state,
        run_id=result.run_id,
        started_at=datetime.fromisoformat(result.started_at),
        finished_at=datetime.fromisoformat(result.finished_at),
        status=result.status,
        branch_status=branch_status,
        consumed_occurrences=consumed,
        config_path=config.config_path,
        config_fingerprint=fingerprint,
    )
    write_state(config.paths.state_path, next_state)


def _persist_run_detail(root: Path, result: RunResult) -> None:
    # Guarda un JSON por run_id para trazabilidad fina, independiente del estado resumido.
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{result.run_id}.json"
    path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def _result(
    *,
    run_id: str,
    started: datetime,
    status: str,
    dry_run: bool,
    reasons: tuple[str, ...],
    due_occurrences: tuple[str, ...] = (),
    branches: dict[str, BranchResult] | None = None,
    cleanup: dict[str, Any] | None = None,
    error: str | None = None,
) -> RunResult:
    # Factory pequena para estampar finished_at de forma consistente en todos los exits.
    finished = datetime.now(timezone.utc)
    return RunResult(
        run_id=run_id,
        status=status,
        started_at=started.isoformat(),
        finished_at=finished.isoformat(),
        dry_run=dry_run,
        reasons=reasons,
        due_occurrences=due_occurrences,
        branches=branches or {},
        cleanup=cleanup,
        error=error,
    )


def setup_file_logging(log_path: Path, level_name: str) -> None:
    # Anade un FileHandler solo una vez; evita duplicar lineas si run() se llama
    # varias veces en el mismo proceso (por ejemplo desde tests).
    log_path.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    level = getattr(logging, level_name.upper(), logging.INFO)
    root.setLevel(level)
    if not any(isinstance(handler, logging.FileHandler) and Path(handler.baseFilename) == log_path for handler in root.handlers):
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s - %(message)s"))
        root.addHandler(file_handler)
