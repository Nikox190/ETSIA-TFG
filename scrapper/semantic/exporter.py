from __future__ import annotations

# Exportadores JSONL/CSV para guias docentes y errores de scraping semantico.
# El JSONL es la salida principal consumida por el pipeline RAG; los CSV son
# apoyo de inspeccion/debug para saber que catalogo y contenido se extrajo.

import csv
import json
from pathlib import Path
from typing import Any

from scrapper.semantic.models import GuiaDocenteDocumento, GuiaDocenteMeta


def export_jsonl(documentos: list[GuiaDocenteDocumento], output_path: str | Path) -> Path:
    # Exportacion completa desde memoria, usada cuando no hace falta reanudar.
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for documento in documentos:
            handle.write(json.dumps(documento.to_dict(), ensure_ascii=False, sort_keys=True))
            handle.write("\n")
    return path


def append_jsonl_document(documento: GuiaDocenteDocumento, output_path: str | Path) -> Path:
    # Escritura incremental para poder reanudar extracciones largas.
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(documento.to_dict(), ensure_ascii=False, sort_keys=True))
        handle.write("\n")
        handle.flush()
    return path


def load_document_keys(output_path: str | Path) -> set[tuple[str, str, str]]:
    # Lee solo claves estables del JSONL existente para saber que guias ya
    # fueron extraidas en una ejecucion anterior.
    path = Path(output_path)
    if not path.exists():
        return set()
    keys = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                doc = json.loads(line)
            except json.JSONDecodeError:
                continue
            keys.add(
                (
                    doc.get("curso_academico") or "",
                    doc.get("titulacion_nombre") or "",
                    doc.get("codigo_asignatura") or "",
                )
            )
    return keys


def load_error_keys(output_path: str | Path) -> set[tuple[str, str, str]]:
    # Igual que load_document_keys, pero sobre errores ya registrados. Evita
    # duplicar incidencias al reanudar un scraping.
    path = Path(output_path)
    if not path.exists():
        return set()
    keys = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                error = json.loads(line)
            except json.JSONDecodeError:
                continue
            keys.add(
                (
                    error.get("curso_academico") or "",
                    error.get("titulacion_nombre") or "",
                    error.get("codigo_asignatura") or "",
                )
            )
    return keys


def export_debug_csv(
    documentos: list[GuiaDocenteDocumento],
    output_path: str | Path,
) -> Path:
    # CSV resumido para auditoria humana: no sustituye al JSONL, solo permite
    # revisar volumen, fuente y tamanos de texto rapidamente.
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "titulacion_nombre",
        "tipo_titulacion",
        "curso_academico",
        "curso_bloque",
        "codigo_asignatura",
        "nombre_asignatura",
        "creditos",
        "cuatrimestre",
        "caracter",
        "fuente_tipo",
        "source_url",
        "texto_chars",
        "num_secciones",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for doc in documentos:
            writer.writerow(
                {
                    "titulacion_nombre": doc.titulacion_nombre,
                    "tipo_titulacion": doc.tipo_titulacion,
                    "curso_academico": doc.curso_academico,
                    "curso_bloque": doc.curso_bloque,
                    "codigo_asignatura": doc.codigo_asignatura,
                    "nombre_asignatura": doc.nombre_asignatura,
                    "creditos": doc.creditos,
                    "cuatrimestre": doc.cuatrimestre,
                    "caracter": doc.caracter,
                    "fuente_tipo": doc.fuente_tipo,
                    "source_url": doc.source_url,
                    "texto_chars": len(doc.texto_completo_limpio),
                    "num_secciones": len(doc.secciones),
                }
            )
    return path


def append_debug_csv_row(documento: GuiaDocenteDocumento, output_path: str | Path) -> Path:
    # Version incremental del CSV de debug, sincronizada con append_jsonl_document.
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "titulacion_nombre",
        "tipo_titulacion",
        "curso_academico",
        "curso_bloque",
        "codigo_asignatura",
        "nombre_asignatura",
        "creditos",
        "cuatrimestre",
        "caracter",
        "fuente_tipo",
        "source_url",
        "texto_chars",
        "num_secciones",
    ]
    needs_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if needs_header:
            writer.writeheader()
        writer.writerow(
            {
                "titulacion_nombre": documento.titulacion_nombre,
                "tipo_titulacion": documento.tipo_titulacion,
                "curso_academico": documento.curso_academico,
                "curso_bloque": documento.curso_bloque,
                "codigo_asignatura": documento.codigo_asignatura,
                "nombre_asignatura": documento.nombre_asignatura,
                "creditos": documento.creditos,
                "cuatrimestre": documento.cuatrimestre,
                "caracter": documento.caracter,
                "fuente_tipo": documento.fuente_tipo,
                "source_url": documento.source_url,
                "texto_chars": len(documento.texto_completo_limpio),
                "num_secciones": len(documento.secciones),
            }
        )
        handle.flush()
    return path


def append_error_jsonl(error: dict[str, Any], output_path: str | Path) -> Path:
    # Los errores se guardan en JSONL para conservar contexto por guia sin
    # detener todo el scraping del curso.
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(error, ensure_ascii=False, sort_keys=True))
        handle.write("\n")
        handle.flush()
    return path


def export_meta_csv(metas: list[GuiaDocenteMeta], output_path: str | Path) -> Path:
    # Catalogo completo descubierto antes de descargar contenidos. Sirve para
    # comparar cuantas guias habia frente a cuantas se pudieron extraer.
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "titulacion_nombre",
        "tipo_titulacion",
        "curso_academico",
        "curso_bloque",
        "codigo_asignatura",
        "nombre_asignatura",
        "creditos",
        "cuatrimestre",
        "caracter",
        "html_url",
        "pdf_url",
        "listado_url",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for meta in metas:
            writer.writerow({field: getattr(meta, field) for field in fields})
    return path
