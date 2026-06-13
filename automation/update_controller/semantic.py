from __future__ import annotations

# Rama semantica del controlador: refresca guias, compara documentos,
# actualiza chunks/Chroma y conserva backups para rollback.
# Trabaja de forma incremental: scrapea en temporal, preserva guias que fallan,
# reescribe el corpus del curso y recalcula solo chunks/embeddings afectados.

import json
import shutil
import gc
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .runner import BranchResult
from .tabular import safe_rmtree, target_years


def run_semantic(config, *, run_id: str, dry_run: bool) -> BranchResult:
    # Entrada de la rama semantica llamada por runner.py. Si no se fijan cursos,
    # reutiliza la misma inferencia de anos que la rama tabular.
    if not config.pipelines.semantic:
        return BranchResult(False, "disabled", reason="semantic_disabled")
    try:
        courses = config.semantic.courses or tuple(f"{year}-{year + 1}" for year in target_years(datetime.now(timezone.utc).date(), config.tabular))
        results = [process_course(config, course, run_id=run_id, dry_run=dry_run) for course in courses]
        status = "ok" if all(item["status"] == "ok" for item in results) else "failed"
        return BranchResult(True, status, updated=any(item.get("updated") for item in results), reason="semantic_processed", details={"courses": results})
    except Exception as exc:
        return BranchResult(True, "failed", reason="semantic_exception", details={"error": str(exc)})


def process_course(config, course: str, *, run_id: str, dry_run: bool) -> dict[str, Any]:
    # Flujo por curso: ejecutar pipeline en temporal, comparar con corpus actual,
    # aplicar cambios con backup/rollback y limpiar temporales.
    temp_root = config.paths.semantic_tmp_root / run_id
    output_root = temp_root / "corpus"
    try:
        result = run_semantic_pipeline(config, course, output_root)
    except Exception as exc:
        if semantic_source_unavailable(exc):
            safe_rmtree(temp_root, config.paths.semantic_tmp_root)
            return {
                "course": course,
                "status": "ok",
                "updated": False,
                "reason": "semantic_source_unavailable",
                "error": str(exc),
            }
        raise
    scraped_paths = semantic_course_paths(output_root, course)
    current_paths = semantic_course_paths(config.paths.semantic_root, course)
    if not semantic_course_is_complete(result, scraped_paths):
        # Un scrape incompleto no reemplaza corpus: se conserva la version actual.
        safe_rmtree(temp_root, config.paths.semantic_tmp_root)
        return {"course": course, "status": "ok", "updated": False, "reason": "semantic_scrape_incomplete", "scrape_result": result}
    current = read_jsonl(current_paths["output"])
    scraped = read_jsonl(scraped_paths["output"])
    failed_keys = failed_semantic_guide_keys(read_jsonl(scraped_paths["errors_output"]))
    diff = diff_semantic_guides(current, scraped, failed_keys)
    summary = {
        "course": course,
        "status": "ok",
        "updated": False,
        "reason": "no_changes" if not diff["changed"] else "content_diff",
        "diff": {key: value for key, value in diff.items() if key not in {"merged_documents", "updated_documents"}},
    }
    if not diff["changed"]:
        # No hay cambios reales de documentos; los sidecars nuevos se descartan.
        safe_rmtree(temp_root, config.paths.semantic_tmp_root)
        return summary
    # Las guias que fallaron en el nuevo scrape se preservan para no perder corpus valido.
    if dry_run:
        safe_rmtree(temp_root, config.paths.semantic_tmp_root)
        return {**summary, "reason": "dry_run_would_update"}
    backup_path = backup_semantic_assets(config, run_id)
    try:
        # Desde aqui se tocan corpus/chunks/vector DB; ante fallo se restaura backup completo.
        apply_semantic_course_update(config, course, current_paths, scraped_paths, diff)
    except Exception as exc:
        # En Windows, el traceback puede mantener vivo el cliente Chroma que
        # abrio ficheros del indice; se limpia antes de borrar/restaurar carpetas.
        original_error = f"{type(exc).__name__}: {exc}"
        exc.__traceback__ = None
        del exc
        gc.collect()
        try:
            restore_semantic_assets(config, backup_path)
        except Exception as restore_exc:
            restore_error = f"{type(restore_exc).__name__}: {restore_exc}"
            restore_exc.__traceback__ = None
            del restore_exc
            gc.collect()
            safe_rmtree(temp_root, config.paths.semantic_tmp_root)
            raise RuntimeError(f"semantic_apply_failed: {original_error}; semantic_restore_failed: {restore_error}")
        safe_rmtree(temp_root, config.paths.semantic_tmp_root)
        raise RuntimeError(f"semantic_apply_failed: {original_error}")
    safe_rmtree(temp_root, config.paths.semantic_tmp_root)
    return {**summary, "updated": True, "backup_path": str(backup_path)}


def run_semantic_pipeline(config, course: str, output_root: Path) -> dict[str, Any]:
    # Llama al pipeline semantico real limitado a guias docentes del curso indicado.
    from scrapper.semantic.pipeline import run_pipeline

    results = run_pipeline(
        courses=[course],
        output_root=output_root,
        sources=["guides"],
        timeout=config.semantic.timeout,
        retries=config.semantic.retries,
        html_timeout=config.semantic.html_timeout,
        html_retries=config.semantic.html_retries,
        verify_ssl=not config.semantic.insecure,
        no_resume=True,
        max_titulaciones=config.semantic.max_titulaciones,
        max_guias=config.semantic.max_guias,
        adopt_legacy_2023=False,
    )
    guide_results = (results.get("sources") or {}).get("guides") or []
    if len(guide_results) != 1:
        raise RuntimeError(f"Se esperaba un resultado semantico para {course}, recibidos {len(guide_results)}.")
    return guide_results[0]


def semantic_course_paths(root: Path, course: str) -> dict[str, Path]:
    # Convencion de rutas compartida entre corpus final y scrape temporal.
    course_root = root / "courses" / course
    return {
        "root": course_root,
        "output": course_root / "guias_docentes.jsonl",
        "debug_csv": course_root / "guias_docentes_debug.csv",
        "meta_csv": course_root / "guias_docentes_catalogo.csv",
        "errors_output": course_root / "guias_docentes_errors.jsonl",
    }


def semantic_course_is_complete(course_result: dict[str, Any], paths: dict[str, Path]) -> bool:
    # Criterio defensivo: exige JSONL con documentos y, si hay catalogo, que
    # documentos + errores cubran al menos el catalogo esperado.
    documents_total = int(course_result.get("documents_total") or 0)
    errors_total = int(course_result.get("errors_total") or 0)
    catalog_count = int(course_result.get("catalog_count") or 0)
    return paths["output"].exists() and documents_total > 0 and (catalog_count <= 0 or documents_total + errors_total >= catalog_count)


def semantic_source_unavailable(exc: Exception) -> bool:
    # Un curso futuro puede no tener aun pagina de guias publicada. Ese caso
    # no debe invalidar una actualizacion completa del resto de fuentes.
    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    if status_code == 404:
        return True
    return "404 Client Error" in str(exc)


def diff_semantic_guides(current_documents: list[dict[str, Any]], scraped_documents: list[dict[str, Any]], failed_keys: set[tuple[str, str, str]]) -> dict[str, Any]:
    # Compara guias por clave academica estable y hash de contenido serializado.
    # Las guias que fallaron en el scrape nuevo se preservan desde el corpus actual.
    current_by_key = {guide_key(item): item for item in current_documents}
    scraped_by_key = {guide_key(item): item for item in scraped_documents}
    current_keys = set(current_by_key)
    scraped_keys = set(scraped_by_key)
    added = scraped_keys - current_keys
    missing = current_keys - scraped_keys
    preserved_failed = missing & failed_keys
    removed = missing - failed_keys
    shared = current_keys & scraped_keys
    changed = {key for key in shared if guide_content_hash(current_by_key[key]) != guide_content_hash(scraped_by_key[key])}
    affected_old = [current_by_key[key] for key in sorted(removed | changed)]
    affected_new = [scraped_by_key[key] for key in sorted(added | changed)]
    affected_ids = sorted({guide_document_id(item) for item in affected_old + affected_new})
    merged_keys = scraped_keys | preserved_failed
    # merged_documents es el corpus final del curso; updated_documents son solo
    # documentos nuevos/cambiados que necesitan nuevos chunks y embeddings.
    return {
        "changed": bool(added or removed or changed),
        "new": len(added),
        "changed_guides": len(changed),
        "removed": len(removed),
        "preserved_failed": len(preserved_failed),
        "current_total": len(current_by_key),
        "scraped_total": len(scraped_by_key),
        "affected_document_ids": affected_ids,
        "updated_documents": affected_new,
        "merged_documents": [scraped_by_key[key] if key in scraped_by_key else current_by_key[key] for key in sorted(merged_keys)],
    }


def apply_semantic_course_update(config, course: str, current_paths: dict[str, Path], scraped_paths: dict[str, Path], diff: dict[str, Any]) -> None:
    # Orden de aplicacion: corpus y sidecars, manifest, chunks y por ultimo Chroma.
    # Si cualquier paso falla, process_course restaura el backup externo.
    write_jsonl(current_paths["output"], diff["merged_documents"])
    copy_sidecars(scraped_paths, current_paths)
    rebuild_semantic_manifest(config.paths.semantic_root)
    update_semantic_chunks(config.paths.semantic_root, diff["affected_document_ids"], diff["updated_documents"])
    update_chroma(config.paths.vector_db_root, config.paths.semantic_root, diff["affected_document_ids"])


def update_semantic_chunks(semantic_root: Path, affected_document_ids: list[str], updated_documents: list[dict[str, Any]]) -> None:
    # Reutiliza los chunks no afectados y reconstruye solo los documentos nuevos/cambiados.
    from rag_app.chunking import build_chunks_for_document

    chunks_path = semantic_root / "chunks" / "semantic_chunks.jsonl"
    legacy_chunks_path = semantic_root / "chunks" / "guias_docentes_chunks.jsonl"
    if not chunks_path.exists() and legacy_chunks_path.exists():
        # Compatibilidad con nombres antiguos de chunks mientras se migra el corpus.
        chunks_path = legacy_chunks_path
    existing = [chunk for chunk in read_jsonl(chunks_path) if chunk.get("document_id") not in set(affected_document_ids)]
    new_chunks = []
    for document in updated_documents:
        # Mantiene los parametros de chunking usados por el pipeline semantico principal.
        new_chunks.extend(asdict(chunk) for chunk in build_chunks_for_document(document, max_chars=1800, overlap_chars=180, min_chars=120))
    final_chunks_path = semantic_root / "chunks" / "semantic_chunks.jsonl"
    write_jsonl(final_chunks_path, sorted(existing + new_chunks, key=lambda item: (str(item.get("document_type")), str(item.get("curso_academico")), str(item.get("document_id")), int(item.get("chunk_index") or 0))))
    stats_path = semantic_root / "chunks" / "semantic_chunks_stats.json"
    by_course = Counter(chunk.get("curso_academico") for chunk in existing + new_chunks)
    by_type = Counter(chunk.get("document_type") or "guia_docente" for chunk in existing + new_chunks)
    by_source = Counter(chunk.get("fuente_tipo") for chunk in existing + new_chunks)
    stats_path.write_text(
        json.dumps(
            {
                "chunks_generated": len(existing + new_chunks),
                "chunks_by_document_type": dict(by_type),
                "chunks_by_course": dict(by_course),
                "chunks_by_source": dict(by_source),
                "updated_at": datetime.now(timezone.utc).isoformat(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def update_chroma(vector_db_root: Path, semantic_root: Path, affected_document_ids: list[str]) -> None:
    # Se actualizan solo los documentos afectados para evitar reconstruir todo el indice.
    from rag_app.chroma_index import DEFAULT_COLLECTION, chroma_metadata, load_chromadb
    from rag_app.embeddings import create_embedding_backend, default_embedding_spec, ensure_embedding_compatibility

    chunks = read_jsonl(semantic_root / "chunks" / "semantic_chunks.jsonl")
    affected = [chunk for chunk in chunks if chunk.get("document_id") in set(affected_document_ids)]
    if not affected:
        # Puede ocurrir si el diff solo elimina documentos ya sin chunks persistidos.
        return
    embedding_spec = default_embedding_spec()
    chromadb = load_chromadb()
    client = None
    collection = None
    try:
        # Abrir y cerrar explicitamente es importante en Windows: Chroma mantiene
        # ficheros HNSW abiertos y bloquea data_level0.bin si el cliente queda vivo.
        client = chromadb.PersistentClient(path=str(vector_db_root))
        collection = client.get_or_create_collection(
            name=DEFAULT_COLLECTION,
            metadata={"hnsw:space": "cosine", **embedding_spec.to_metadata()},
        )
        ensure_embedding_compatibility(collection.metadata, embedding_spec, context="indice ChromaDB")
        embedding_backend = create_embedding_backend(embedding_spec)
        for document_id in affected_document_ids:
            # Delete+upsert evita duplicados si cambia el numero de chunks de un documento.
            collection.delete(where={"document_id": document_id})
        embeddings = embedding_backend.embed_documents([chunk["texto"] for chunk in affected])
        collection.upsert(
            ids=[chunk["chunk_id"] for chunk in affected],
            documents=[chunk["texto"] for chunk in affected],
            metadatas=[chroma_metadata(chunk) for chunk in affected],
            embeddings=embeddings,
        )
    finally:
        collection = None
        if client is not None:
            close = getattr(client, "close", None)
            if callable(close):
                close()
            else:
                system = getattr(client, "_system", None)
                stop = getattr(system, "stop", None)
                if callable(stop):
                    stop()
        client = None
        gc.collect()


def rebuild_semantic_manifest(semantic_root: Path) -> Path:
    # Reconstruye manifest.json desde el estado real en disco despues de reemplazar un curso.
    from scrapper.semantic.pipeline import build_course_url

    courses = []
    for root in sorted((semantic_root / "courses").glob("*")):
        if not root.is_dir():
            continue
        # Cada carpeta de courses/<curso> se convierte en una entrada de manifest.
        course = root.name
        paths = semantic_course_paths(semantic_root, course)
        courses.append(
            {
                "course": course,
                "curso_academico": course,
                "base_url": build_course_url(course),
                "catalog_count": max(count_lines(paths["meta_csv"]) - 1, 0),
                "documents_total": len(read_jsonl(paths["output"])),
                "errors_total": len(read_jsonl(paths["errors_output"])),
                "output": str(paths["output"]),
                "debug_csv": str(paths["debug_csv"]),
                "meta_csv": str(paths["meta_csv"]),
                "errors_output": str(paths["errors_output"]),
                "course_root": str(paths["root"]),
            }
        )
    manifest_path = semantic_root / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    regulations = {
        # Normativa y plazos se mantienen en el manifest aunque esta rama solo
        # refresque guias; asi el corpus completo sigue siendo autodescriptivo.
        "source_page_url": "https://www.uhu.es/etsi/estudiantes-2/normativa/",
        "documents_total": len(read_jsonl(semantic_root / "regulations" / "normativa.jsonl")),
        "errors_total": len(read_jsonl(semantic_root / "regulations" / "normativa_errors.jsonl")),
        "output": str(semantic_root / "regulations" / "normativa.jsonl"),
        "errors_output": str(semantic_root / "regulations" / "normativa_errors.jsonl"),
    }
    deadlines = {
        "source_page_url": "https://www.uhu.es/etsi/estudiantes-2/plazos-de-interes/",
        "documents_total": len(read_jsonl(semantic_root / "deadlines" / "plazos_interes.jsonl")),
        "errors_total": len(read_jsonl(semantic_root / "deadlines" / "plazos_interes_errors.jsonl")),
        "output": str(semantic_root / "deadlines" / "plazos_interes.jsonl"),
        "errors_output": str(semantic_root / "deadlines" / "plazos_interes_errors.jsonl"),
    }
    manifest_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "kind": "semantic_corpus",
                "sources": {"guides": courses, "regulations": regulations, "deadlines": deadlines},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest_path


def backup_semantic_assets(config, run_id: str) -> Path:
    # Copia corpus semantico y Chroma antes de tocar nada incrementalmente.
    backup_root = config.paths.backup_root / f"{run_id}_before_semantic_refresh"
    suffix = 0
    while backup_root.exists():
        # Evita colisiones si se relanza con el mismo run_id durante pruebas.
        suffix += 1
        backup_root = config.paths.backup_root / f"{run_id}_before_semantic_refresh_{suffix}"
    backup_root.mkdir(parents=True)
    if config.paths.semantic_root.exists():
        shutil.copytree(config.paths.semantic_root, backup_root / "guias_docentes")
    if config.paths.vector_db_root.exists():
        shutil.copytree(config.paths.vector_db_root, backup_root / "chroma")
    return backup_root


def restore_semantic_assets(config, backup_root: Path) -> None:
    # Rollback de carpetas completas: simple y robusto frente a fallos a mitad
    # de manifest, chunks o vector DB.
    semantic_backup = backup_root / "guias_docentes"
    chroma_backup = backup_root / "chroma"
    if semantic_backup.exists():
        if config.paths.semantic_root.exists():
            rmtree_with_retries(config.paths.semantic_root)
        shutil.copytree(semantic_backup, config.paths.semantic_root)
    if chroma_backup.exists():
        if config.paths.vector_db_root.exists():
            rmtree_with_retries(config.paths.vector_db_root)
        shutil.copytree(chroma_backup, config.paths.vector_db_root)


def rmtree_with_retries(path: Path, *, attempts: int = 5, delay_seconds: float = 0.5) -> None:
    # Chroma/SQLite puede liberar handles unos instantes despues de una excepcion.
    last_error: PermissionError | None = None
    for attempt in range(attempts):
        try:
            shutil.rmtree(path)
            return
        except PermissionError as exc:
            last_error = exc
            gc.collect()
            if attempt == attempts - 1:
                break
            time.sleep(delay_seconds)
    if last_error is not None:
        raise last_error


def guide_key(document: dict[str, Any]) -> tuple[str, str, str]:
    # Clave academica de comparacion: curso + asignatura + titulacion normalizada.
    return (
        str(document.get("curso_academico") or ""),
        str(document.get("codigo_asignatura") or ""),
        semantic_key_text(document.get("titulacion_nombre")),
    )


def guide_content_hash(document: dict[str, Any]) -> str:
    # Hash de documento completo para detectar cambios de texto o metadatos relevantes.
    import hashlib

    raw = json.dumps(document, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def guide_document_id(document: dict[str, Any]) -> str:
    # Debe coincidir con el stable_id usado por chunking para localizar chunks existentes.
    from rag_app.chunking import stable_id

    return stable_id(document.get("curso_academico"), document.get("titulacion_nombre"), document.get("codigo_asignatura"), document.get("source_url"))


def failed_semantic_guide_keys(errors: list[dict[str, Any]]) -> set[tuple[str, str, str]]:
    # Convierte errores del scrape nuevo en claves preservables del corpus anterior.
    return {(str(item.get("curso_academico") or ""), str(item.get("codigo_asignatura") or ""), semantic_key_text(item.get("titulacion_nombre"))) for item in errors}


def semantic_key_text(value: Any) -> str:
    # Normalizacion suave para comparar nombres de titulacion sin depender de mayusculas/espacios.
    return " ".join(str(value or "").casefold().split())


def copy_sidecars(source_paths: dict[str, Path], target_paths: dict[str, Path]) -> None:
    # Sidecars de diagnostico/catalogo acompanan al JSONL principal del curso.
    target_paths["root"].mkdir(parents=True, exist_ok=True)
    for key in ("debug_csv", "meta_csv", "errors_output"):
        source = source_paths[key]
        target = target_paths[key]
        if source.exists():
            shutil.copy2(source, target)
        elif target.exists():
            target.unlink()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    # Lectura tolerante a ficheros ausentes; permite arrancar desde corpus vacio.
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    # JSONL estable: una fila por documento, sort_keys para diffs reproducibles.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def count_lines(path: Path) -> int:
    # Usado para estimar entradas de CSV/JSONL sin cargar todo cuando solo importa el total.
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for _ in handle)
