from __future__ import annotations

# Rama tabular del controlador: scrapea lotes, compara huellas,
# hace backup MySQL y reemplaza cursos de forma transaccional.
# Su objetivo es publicar datos tabulares nuevos solo cuando el lote descargado
# cambia respecto al ultimo lote cargado y supera validaciones basicas.

import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from database.connection import connect_tabular_db, load_tabular_db_config
from project_paths import PROJECT_ROOT
from tabular.loader import load_lote
from tabular.repositories import (
    LoteRepository,
    SourceRepository,
    fingerprint_counter,
    payload_hash,
    source_documents_from_lote,
)

from .runner import BranchResult


def run_tabular(config, *, run_id: str, dry_run: bool) -> BranchResult:
    # Entrada de la rama tabular llamada por runner.py. Procesa todos los anos
    # objetivo y encapsula excepciones en BranchResult para no romper el contrato.
    if not config.pipelines.tabular:
        return BranchResult(False, "disabled", reason="tabular_disabled")
    try:
        years = target_years(datetime.now(timezone.utc).date(), config.tabular)
        year_results = [process_year(config, year, run_id=run_id, dry_run=dry_run) for year in years]
        status = "ok" if all(item["status"] == "ok" for item in year_results) else "failed"
        return BranchResult(
            enabled=True,
            status=status,
            updated=any(item.get("updated") for item in year_results),
            reason="tabular_processed",
            details={"years": year_results},
        )
    except Exception as exc:
        return BranchResult(True, "failed", reason="tabular_exception", details={"error": str(exc)})


def target_years(today: date, tabular_config) -> list[int]:
    # Si la config fija anos, manda la config. Si no, se infiere el curso actual
    # y opcionalmente el siguiente para preparar datos antes de septiembre.
    if tabular_config.years:
        return sorted(set(tabular_config.years))
    current = today.year if today.month >= tabular_config.academic_year_start_month else today.year - 1
    years = [current]
    if today.month >= tabular_config.next_course_from_month:
        years.append(current + 1)
    return sorted(set(years))


def process_year(config, year: int, *, run_id: str, dry_run: bool) -> dict[str, Any]:
    # Procesa un curso academico completo: scrape temporal, validacion, diff,
    # archivado y reemplazo transaccional en MySQL si hay cambios.
    id_cal = resolve_id_cal(year, config.tabular)
    if dry_run:
        # Dry-run no scrapea ni carga; devuelve el lote actual para saber que tocaria evaluar.
        with connect_tabular_db() as connection:
            latest = LoteRepository(connection).latest_for_year(year)
        return {
            "year": year,
            "status": "ok",
            "updated": False,
            "reason": "dry_run_would_scrape",
            "id_cal": id_cal,
            "latest_lote": dict(latest) if latest is not None else None,
        }

    lote_path = scrape_year(config, year, id_cal, run_id)
    has_errors, summary = lote_has_errors(lote_path)
    if has_errors:
        # Un lote incompleto se descarta antes de tocar archivo historico o base de datos.
        safe_rmtree(lote_path, config.paths.tabular_tmp_root)
        return {"year": year, "status": "ok", "updated": False, "reason": "scrape_incomplete", "summary": summary}

    with connect_tabular_db() as connection:
        # La comparacion se hace contra fingerprints de fuentes, no por timestamp del lote.
        diff = diff_lote_against_db(connection, year, lote_path)

    if not diff["changed"]:
        # Sin cambios de contenido, el temporal no se conserva para evitar ruido en data/raw.
        safe_rmtree(lote_path, config.paths.tabular_tmp_root)
        return {"year": year, "status": "ok", "updated": False, "reason": "no_changes", "diff": diff}

    # Solo se archiva y carga en MySQL cuando la huella del lote cambia.
    archived_lote = archive_lote(lote_path, config.paths.tabular_archive_root)
    replacement = replace_course_transactionally(
        lote_path=archived_lote,
        year=year,
        run_id=run_id,
        backup_root=config.paths.backup_root,
        allow_without_backup=config.tabular.allow_without_backup,
    )
    status = replacement.get("status", "ok")
    return {
        "year": year,
        "status": status,
        "updated": status == "ok",
        "reason": "content_diff" if status == "ok" else replacement.get("reason", "replacement_failed"),
        "diff": diff,
        **replacement,
    }


def scrape_year(config, year: int, id_cal: int, run_id: str) -> Path:
    # Ejecuta el scraper tabular como subprocess para reutilizar exactamente la CLI
    # de scrapper.tabular y aislar su salida temporal bajo u/tabular.
    output_root = config.paths.tabular_tmp_root
    output_root.mkdir(parents=True, exist_ok=True)
    before = {path.resolve() for path in output_root.glob("lote_*") if path.is_dir()}
    # year-exam usa year + 1 porque el endpoint de examenes historicamente recibe
    # el segundo ano del curso para algunas consultas.
    command = [
        sys.executable,
        "-m",
        "scrapper.tabular.scrape_all_titulaciones",
        "--year-cal",
        str(year),
        "--year-exam",
        str(year + 1),
        "--id-cal",
        str(id_cal),
        "--cuatrs",
        config.tabular.cuatrs,
        "--output-root",
        str(output_root),
        "--timeout",
        str(config.tabular.timeout),
    ]
    if config.tabular.insecure:
        command.append("--insecure")
    if config.tabular.max_titulaciones is not None:
        command.extend(["--max-titulaciones", str(config.tabular.max_titulaciones)])
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    lotes = sorted(path for path in output_root.glob("lote_*") if path.is_dir() and path.resolve() not in before)
    if len(lotes) != 1:
        # Detecta salidas ambiguas: un run debe producir exactamente un lote nuevo.
        raise RuntimeError(f"Se esperaba exactamente un lote temporal; encontrados {len(lotes)}.")
    return lotes[0]


def replace_course_transactionally(
    *,
    lote_path: Path,
    year: int,
    run_id: str,
    backup_root: Path,
    allow_without_backup: bool,
) -> dict[str, Any]:
    # El backup protege frente a fallos externos; la carga en si usa transaccion MySQL.
    try:
        backup_path = create_mysql_dump(backup_root, run_id=run_id, year=year)
    except Exception as exc:
        if not allow_without_backup:
            return {
                "status": "failed",
                "reason": "backup_failed",
                "rollback_applied": True,
                "manual_recovery_required": False,
                "error": str(exc),
            }
        backup_path = None

    with connect_tabular_db() as connection:
        repo = LoteRepository(connection)
        connection.begin()
        try:
            # Se borra el curso anterior dentro de la misma transaccion que carga
            # el lote nuevo, de forma que un fallo restaura automaticamente.
            deleted_lotes = repo.delete_course_lotes(year)
            result = load_lote(connection, lote_path)
            validation = validate_loaded_course(connection, lote_path, year)
            if not validation.ok:
                raise RuntimeError(f"Validacion fallida: {validation.details}")
            connection.commit()
        except Exception as exc:
            connection.rollback()
            return {
                "status": "failed",
                "reason": "load_or_validation_failed",
                "rollback_applied": True,
                "manual_recovery_required": False,
                "backup_created": str(backup_path) if backup_path else None,
                "error": str(exc),
            }

    return {
        "status": "ok",
        "replacement_mode": "mysql_transaction",
        "rollback_applied": False,
        "manual_recovery_required": False,
        "backup_created": str(backup_path) if backup_path else None,
        "deleted_lotes": deleted_lotes,
        "validation": validation.details,
        "loaded": {
            "lote_id": result.lote_id,
            "lote_name": result.lote_name,
            "stats": result.stats,
        },
    }


@dataclass(frozen=True)
class ValidationResult:
    # Validacion post-carga minima: comprueba que el lote esperado existe y que
    # hay fuentes cargadas para el curso reemplazado.
    ok: bool
    details: dict[str, Any]


def validate_loaded_course(connection, lote_path: Path, year: int) -> ValidationResult:
    # Compara el numero de fuentes esperadas desde el JSON con las persistidas en MySQL.
    expected_sources = len(source_documents_from_lote(lote_path))
    row = LoteRepository(connection).latest_for_year(year)
    if row is None:
        return ValidationResult(False, {"reason": "missing_lote", "expected_year": year})
    source_count = connection.execute(
        "SELECT COUNT(*) AS total FROM fuentes_scrapeo WHERE lote_id = %s",
        (row["id"],),
    ).fetchone()["total"]
    ok = int(source_count) >= expected_sources and int(source_count) > 0
    return ValidationResult(ok, {"expected_sources": expected_sources, "loaded_sources": source_count, "lote_id": row["id"]})


def create_mysql_dump(backup_root: Path, *, run_id: str, year: int) -> Path:
    # Backup completo de la base tabular antes de reemplazar un curso. Usa MYSQL_PWD
    # en el entorno para evitar poner la password en argumentos del proceso.
    executable = shutil.which("mysqldump")
    if not executable:
        raise RuntimeError("No se encontro `mysqldump` en PATH.")
    cfg = load_tabular_db_config()
    backup_root.mkdir(parents=True, exist_ok=True)
    target = backup_root / f"{run_id}_before_replace_{year}_{year + 1}.sql"
    env = dict(os.environ)
    env["MYSQL_PWD"] = cfg.password
    command = [
        executable,
        "--host",
        cfg.host,
        "--port",
        str(cfg.port),
        "--user",
        cfg.user,
        "--default-character-set",
        cfg.charset,
        cfg.database,
    ]
    with target.open("w", encoding="utf-8") as handle:
        subprocess.run(command, stdout=handle, stderr=subprocess.PIPE, text=True, env=env, check=True)
    return target


def resolve_id_cal(year: int, tabular_config) -> int:
    # Prioridad de id_cal: override explicito, ultimo lote valido de ese ano,
    # default de configuracion. Asi se conserva continuidad entre ejecuciones.
    if tabular_config.id_cal is not None:
        return tabular_config.id_cal
    with connect_tabular_db() as connection:
        row = LoteRepository(connection).latest_for_year(year)
        if row is not None and row["id_cal_param"] is not None:
            return int(row["id_cal_param"])
    return tabular_config.default_id_cal


def diff_lote_against_db(connection, year: int, lote_path: Path) -> dict[str, Any]:
    # Calcula diferencias por multiconjunto de fingerprints; asi detecta altas,
    # bajas y cambios aunque los documentos aparezcan en otro orden.
    latest = LoteRepository(connection).latest_for_year(year)
    new_counter = fingerprint_counter(source_documents_from_lote(lote_path))
    if latest is None:
        return {"changed": True, "reason": "no_previous_lote", "latest_lote": None, "new_sources": sum(new_counter.values())}
    old_counter = SourceRepository(connection).fingerprint_counter_from_db(int(latest["id"]))
    added = new_counter - old_counter
    removed = old_counter - new_counter
    changed = bool(added or removed)
    return {
        "changed": changed,
        "reason": "content_diff" if changed else "no_changes",
        "latest_lote": dict(latest),
        "new_sources": sum(new_counter.values()),
        "added_or_changed_sources": sum(added.values()),
        "removed_sources": sum(removed.values()),
    }


def lote_has_errors(lote_path: Path) -> tuple[bool, dict[str, Any]]:
    # summary.json es el contrato del scraper: si falta o contiene errores,
    # el controlador no publica el lote.
    summary_path = lote_path / "summary.json"
    if not summary_path.exists():
        return True, {"reason": "missing_summary"}
    summary = read_json(summary_path)
    totals = summary.get("totales") or {}
    has_errors = bool(summary.get("errores")) or int(totals.get("titulaciones_con_error") or 0) > 0
    return has_errors, summary


def archive_lote(lote_path: Path, archive_root: Path) -> Path:
    # Mueve el lote temporal a data/raw antes de cargarlo para conservar evidencia
    # exacta de lo que se publico en MySQL.
    archive_root.mkdir(parents=True, exist_ok=True)
    target = archive_root / lote_path.name
    if target.exists():
        target = archive_root / f"{lote_path.name}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    shutil.move(str(lote_path), str(target))
    return target


def read_json(path: Path) -> dict[str, Any]:
    # Helper pequeno para mantener parseo JSON consistente en este modulo.
    return json.loads(path.read_text(encoding="utf-8"))


def safe_rmtree(path: Path, allowed_root: Path) -> None:
    # Guardarrail contra borrados accidentales fuera del arbol temporal esperado.
    resolved = path.resolve()
    allowed = allowed_root.resolve()
    if resolved == allowed or allowed not in resolved.parents:
        raise RuntimeError(f"Ruta no segura para borrar: {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)


__all__ = [
    "Counter",
    "payload_hash",
    "fingerprint_counter",
    "source_documents_from_lote",
    "run_tabular",
    "target_years",
    "process_year",
    "resolve_id_cal",
    "diff_lote_against_db",
]
