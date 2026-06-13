from __future__ import annotations

# Limpieza de backups, temporales y corpus semanticos huerfanos.
# Se ejecuta como fase auxiliar del controlador para evitar que backups y lotes
# temporales crezcan indefinidamente entre actualizaciones programadas.

import json
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .config import CleanupConfig, PathsConfig


@dataclass(frozen=True)
class CleanupResult:
    # Resumen agregado que runner.py inserta en el resultado JSON de la ejecucion.
    status: str = "ok"
    deleted_count: int = 0
    freed_bytes: int = 0
    details: dict[str, dict] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "deleted_count": self.deleted_count,
            "freed_bytes": self.freed_bytes,
            "details": self.details,
        }


def run_cleanup(config: CleanupConfig, paths: PathsConfig) -> CleanupResult:
    # Orquesta las limpiezas independientes y suma contadores para una salida compacta.
    if not config.enabled:
        return CleanupResult(status="disabled")
    details = {
        "backups": cleanup_old_backups(
            paths.backup_root,
            keep_last_n=config.backup_keep_last,
            min_age_days=config.backup_min_age_days,
        ),
        "tabular_temporals": cleanup_old_temporals(paths.tabular_tmp_root, max_age_hours=config.temporal_max_age_hours),
        "semantic_temporals": cleanup_old_temporals(paths.semantic_tmp_root, max_age_hours=config.temporal_max_age_hours),
    }
    if config.orphaned_semantic_corpus:
        # Esta limpieza depende del manifest semantico; si se desactiva, nunca
        # toca cursos antiguos aunque no aparezcan en manifest.json.
        details["orphaned_corpus"] = cleanup_orphaned_semantic_corpus(paths.semantic_root)
    deleted_count = sum(int(item.get("deleted_count", 0)) for item in details.values())
    freed_bytes = sum(int(item.get("freed_bytes", 0)) for item in details.values())
    return CleanupResult(deleted_count=deleted_count, freed_bytes=freed_bytes, details=details)


def cleanup_old_backups(backup_root: Path, *, keep_last_n: int, min_age_days: int) -> dict:
    # Siempre conserva los backups mas recientes aunque superen la edad minima.
    if not backup_root.exists():
        return {"deleted_count": 0, "freed_bytes": 0, "deleted_paths": []}
    candidates = sorted((p for p in backup_root.iterdir()), key=lambda p: p.stat().st_mtime, reverse=True)
    min_timestamp = datetime.now(timezone.utc).timestamp() - min_age_days * 86400
    deleted: list[str] = []
    freed = 0
    for path in candidates[keep_last_n:]:
        if path.stat().st_mtime > min_timestamp:
            # Todavia es demasiado reciente; se mantiene aunque no este entre los N ultimos.
            continue
        freed += path_size(path)
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
        deleted.append(str(path))
    return {"deleted_count": len(deleted), "freed_bytes": freed, "deleted_paths": deleted}


def cleanup_old_temporals(tmp_root: Path, *, max_age_hours: int) -> dict:
    # Los temporales son lotes/intermedios de runs anteriores; si siguen vivos
    # pasado el umbral se consideran abandonados.
    if not tmp_root.exists():
        return {"deleted_count": 0, "freed_bytes": 0, "deleted_paths": []}
    threshold = datetime.now(timezone.utc).timestamp() - max_age_hours * 3600
    deleted: list[str] = []
    freed = 0
    for path in tmp_root.iterdir():
        if path.stat().st_mtime > threshold:
            continue
        freed += path_size(path)
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
        deleted.append(str(path))
    return {"deleted_count": len(deleted), "freed_bytes": freed, "deleted_paths": deleted}


def cleanup_orphaned_semantic_corpus(semantic_root: Path) -> dict:
    # Borra carpetas de courses/ que ya no aparecen en manifest.json.
    # Si el manifest no existe o no se puede parsear, no borra nada por prudencia.
    courses_dir = semantic_root / "courses"
    manifest_path = semantic_root / "manifest.json"
    if not courses_dir.exists():
        return {"deleted_count": 0, "freed_bytes": 0, "deleted_paths": []}
    expected: set[str] = set()
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected = {str(item.get("course")) for item in manifest.get("courses", []) if item.get("course")}
        except json.JSONDecodeError:
            expected = set()
    deleted: list[str] = []
    freed = 0
    for path in courses_dir.iterdir():
        if not path.is_dir() or path.name in expected:
            continue
        freed += path_size(path)
        shutil.rmtree(path)
        deleted.append(str(path))
    return {"deleted_count": len(deleted), "freed_bytes": freed, "deleted_paths": deleted}


def path_size(path: Path) -> int:
    # Calcula tamano antes de borrar para reportar bytes liberados.
    if path.is_file():
        return path.stat().st_size
    total = 0
    for child in path.rglob("*"):
        if child.is_file():
            total += child.stat().st_size
    return total
