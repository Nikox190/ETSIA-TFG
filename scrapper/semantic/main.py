from __future__ import annotations

# CLI y flujo principal para extraer guias docentes de un curso.
# Descubre titulaciones desde la pagina indice, parsea cada listado de guias,
# extrae cada guia por HTML con fallback a PDF y guarda salidas incrementales
# para poder reanudar ejecuciones largas sin repetir trabajo ya completado.

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from scrapper.semantic.exporter import (
    append_debug_csv_row,
    append_error_jsonl,
    append_jsonl_document,
    export_debug_csv,
    export_jsonl,
    export_meta_csv,
    load_document_keys,
    load_error_keys,
)
from scrapper.semantic.http_client import HttpClient
from scrapper.semantic.models import GuiaDocenteDocumento, GuiaDocenteMeta
from scrapper.semantic.normalizer import deduplicate_by_key
from scrapper.semantic.scraper_guias_html import parse_guia_html
from scrapper.semantic.scraper_guias_pdf import parse_guia_pdf
from scrapper.semantic.scraper_index import (
    TitulacionListado,
    parse_curso_academico,
    parse_titulaciones_index,
    supplement_titulaciones_for_course,
)
from scrapper.semantic.scraper_listados import parse_listado_guias


LOGGER = logging.getLogger(__name__)
DEFAULT_BASE_URL = (
    "https://www.uhu.es/etsi/informacion-academica/informacion-comun-todos-los-titulos/"
    "guias-docentes/guias-docentes-2023-2024/?cursoActual=1"
)


def scrape_guias_documentos(base_url: str) -> list[GuiaDocenteDocumento]:
    # API sencilla para usar desde codigo: crea y cierra su propio cliente HTTP.
    client = HttpClient()
    try:
        return scrape_guias_documentos_with_client(base_url, client)
    finally:
        client.close()


def scrape_guias_documentos_with_client(
    base_url: str,
    client: HttpClient,
    *,
    max_titulaciones: int | None = None,
    max_guias: int | None = None,
) -> list[GuiaDocenteDocumento]:
    # Flujo en memoria usado por pruebas y llamadas antiguas: indice -> listados
    # -> metadatos -> documentos completos.
    index_html = client.get_text(base_url)
    curso_academico = parse_curso_academico(base_url, index_html)
    titulaciones = parse_titulaciones_index(base_url, index_html)
    if max_titulaciones is not None:
        titulaciones = titulaciones[:max_titulaciones]

    metas: list[GuiaDocenteMeta] = []
    for titulacion in titulaciones:
        # Cada titulacion apunta a un listado propio con filas de asignaturas.
        LOGGER.info("Procesando listado: %s", titulacion.nombre)
        try:
            listado_html = client.get_text(titulacion.listado_url)
            metas.extend(
                parse_listado_guias(
                    titulacion.listado_url,
                    listado_html,
                    titulacion,
                    curso_academico,
                )
            )
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("Error procesando listado %s: %s", titulacion.listado_url, exc)

    metas = deduplicate_by_key(metas, lambda meta: meta.stable_key())
    if max_guias is not None:
        metas = metas[:max_guias]

    documentos: list[GuiaDocenteDocumento] = []
    seen_documents = set()
    for index, meta in enumerate(metas, start=1):
        LOGGER.info(
            "[%s/%s] Extrayendo guia %s %s",
            index,
            len(metas),
            meta.codigo_asignatura,
            meta.nombre_asignatura,
        )
        documento = _extract_document(meta, client)
        if documento is None:
            continue
        key = documento.stable_key()
        if key in seen_documents:
            continue
        seen_documents.add(key)
        documentos.append(documento)

    return documentos


def _extract_document(
    meta: GuiaDocenteMeta,
    client: HttpClient,
    *,
    html_client: HttpClient | None = None,
) -> GuiaDocenteDocumento | None:
    html_client = html_client or client
    # Se prioriza HTML porque suele conservar mejor estructura/secciones; si
    # falla por servidor o formato, se intenta el PDF como respaldo.
    if meta.html_url:
        try:
            html = html_client.get_text(meta.html_url)
            return parse_guia_html(html, meta, meta.html_url)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning(
                "Fallo extrayendo HTML %s (%s). Se intentara PDF si existe.",
                meta.html_url,
                exc,
            )
    if meta.pdf_url:
        try:
            pdf_bytes = client.get_bytes(meta.pdf_url)
            return parse_guia_pdf(pdf_bytes, meta, meta.pdf_url)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Fallo extrayendo PDF %s (%s)", meta.pdf_url, exc)
    LOGGER.warning("Guia sin contenido extraible: %s %s", meta.codigo_asignatura, meta.nombre_asignatura)
    return None


def collect_metas_for_course(
    *,
    base_url: str,
    client: HttpClient,
    max_titulaciones: int | None = None,
    max_guias: int | None = None,
    supplemental_titulaciones: list[TitulacionListado] | None = None,
) -> tuple[str, list[GuiaDocenteMeta]]:
    # Solo descubre catalogo y URLs de guias; no descarga todavia el contenido.
    index_html = client.get_text(base_url)
    curso_academico = parse_curso_academico(base_url, index_html)
    titulaciones = parse_titulaciones_index(base_url, index_html)
    titulaciones = supplement_titulaciones_for_course(
        base_url,
        curso_academico,
        titulaciones,
        supplemental_titulaciones or [],
    )
    if max_titulaciones is not None:
        titulaciones = titulaciones[:max_titulaciones]

    metas: list[GuiaDocenteMeta] = []
    for titulacion in titulaciones:
        try:
            listado_html = client.get_text(titulacion.listado_url)
            parsed = parse_listado_guias(titulacion.listado_url, listado_html, titulacion, curso_academico)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("No se pudo procesar listado %s (%s)", titulacion.listado_url, exc)
            continue
        if parsed:
            metas.extend(parsed)
    metas = deduplicate_by_key(metas, lambda meta: meta.stable_key())
    if max_guias is not None:
        metas = metas[:max_guias]
    return curso_academico, metas


def scrape_course_to_files(
    *,
    base_url: str,
    output: str | Path,
    debug_csv: str | Path,
    meta_csv: str | Path,
    errors_output: str | Path,
    client: HttpClient,
    html_client: HttpClient,
    max_titulaciones: int | None = None,
    max_guias: int | None = None,
    no_resume: bool = False,
    supplemental_titulaciones: list[TitulacionListado] | None = None,
) -> dict[str, Any]:
    if no_resume:
        for path in (Path(output), Path(debug_csv), Path(errors_output)):
            if path.exists():
                path.unlink()

    # Primero se guarda el catalogo completo; luego cada guia se extrae de forma incremental.
    curso_academico, metas = collect_metas_for_course(
        base_url=base_url,
        client=client,
        max_titulaciones=max_titulaciones,
        max_guias=max_guias,
        supplemental_titulaciones=supplemental_titulaciones,
    )
    export_meta_csv(metas, meta_csv)

    completed_keys = load_document_keys(output)
    error_keys = load_error_keys(errors_output)
    # Las claves completadas permiten reanudar: se omite cualquier guia ya
    # presente en el JSONL final aunque se vuelva a recorrer el catalogo.
    LOGGER.info("Curso %s: guias ya presentes en JSONL: %s", curso_academico, len(completed_keys))
    extracted_count = 0
    skipped_count = 0
    failed_count = 0

    for index, meta in enumerate(metas, start=1):
        if meta.stable_key() in completed_keys:
            skipped_count += 1
            continue
        LOGGER.info(
            "[%s/%s] Extrayendo guia %s %s",
            index,
            len(metas),
            meta.codigo_asignatura,
            meta.nombre_asignatura,
        )
        documento = _extract_document(meta, client, html_client=html_client)
        if documento is not None:
            append_jsonl_document(documento, output)
            append_debug_csv_row(documento, debug_csv)
            completed_keys.add(documento.stable_key())
            extracted_count += 1
        else:
            error_key = meta.stable_key()
            if error_key not in error_keys:
                append_error_jsonl(
                    {
                        "curso_academico": meta.curso_academico,
                        "titulacion_nombre": meta.titulacion_nombre,
                        "codigo_asignatura": meta.codigo_asignatura,
                        "nombre_asignatura": meta.nombre_asignatura,
                        "html_url": meta.html_url,
                        "pdf_url": meta.pdf_url,
                        "listado_url": meta.listado_url,
                    },
                    errors_output,
                )
                error_keys.add(error_key)
            failed_count += 1

    result = {
        "curso_academico": curso_academico,
        "base_url": base_url,
        "catalog_count": len(metas),
        "documents_total": len(load_document_keys(output)),
        "documents_new": extracted_count,
        "documents_skipped": skipped_count,
        "errors_new": failed_count,
        "output": str(output),
        "debug_csv": str(debug_csv),
        "meta_csv": str(meta_csv),
        "errors_output": str(errors_output),
    }
    LOGGER.info("Resumen curso %s: %s", curso_academico, json.dumps(result, ensure_ascii=False))
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extrae contenido real de guias docentes ETSI UHU y lo serializa como JSONL."
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Pagina indice de guias docentes.")
    parser.add_argument("--output", default="data/guias_docentes/guias_docentes.jsonl", help="Salida JSONL.")
    parser.add_argument("--debug-csv", default="data/guias_docentes/guias_docentes_debug.csv")
    parser.add_argument("--meta-csv", default="data/guias_docentes/guias_docentes_catalogo.csv")
    parser.add_argument("--max-titulaciones", type=int, default=None)
    parser.add_argument("--max-guias", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument(
        "--html-timeout",
        type=int,
        default=10,
        help="Timeout especifico para guias HTML. Si falla, se pasa rapido a PDF.",
    )
    parser.add_argument(
        "--html-retries",
        type=int,
        default=0,
        help="Reintentos especificos para guias HTML. Por defecto 0 para evitar bloqueos por 500.",
    )
    parser.add_argument(
        "--errors-output",
        default="data/guias_docentes/guias_docentes_errors.jsonl",
        help="JSONL incremental con guias que no se pudieron extraer.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="No reanuda desde el JSONL existente; sobrescribe salidas antes de empezar.",
    )
    parser.add_argument("--insecure", action="store_true", help="Desactiva verificacion SSL.")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # Se usan dos clientes para poder aplicar timeouts mas agresivos a HTML
    # sin penalizar descargas PDF u otras paginas del catalogo.
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    client = HttpClient(timeout=args.timeout, retries=args.retries, verify_ssl=not args.insecure)
    html_client = HttpClient(timeout=args.html_timeout, retries=args.html_retries, verify_ssl=not args.insecure)
    try:
        result = scrape_course_to_files(
            base_url=args.base_url,
            output=args.output,
            debug_csv=args.debug_csv,
            meta_csv=args.meta_csv,
            errors_output=args.errors_output,
            client=client,
            html_client=html_client,
            max_titulaciones=args.max_titulaciones,
            max_guias=args.max_guias,
            no_resume=args.no_resume,
        )
        LOGGER.info("JSONL: %s", Path(result["output"]).resolve())
        LOGGER.info("CSV debug: %s", Path(result["debug_csv"]).resolve())
        LOGGER.info("Errores: %s", Path(result["errors_output"]).resolve())
    finally:
        client.close()
        html_client.close()


if __name__ == "__main__":
    main()
