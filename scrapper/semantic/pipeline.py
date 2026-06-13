from __future__ import annotations

# Pipeline semantica multi-fuente: guias, normativa, plazos y manifiesto del corpus.
# Coordina varios cursos academicos y fuentes documentales, deja cada curso en
# su carpeta `courses/<curso>` y escribe un manifest.json que describe todo el
# corpus que luego consumen chunking, ChromaDB y el runtime RAG.

import argparse
import shutil
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scrapper.semantic.http_client import HttpClient
from scrapper.semantic.main import scrape_course_to_files
from scrapper.semantic.scraper_index import TitulacionListado, parse_titulaciones_index
from scrapper.semantic.scraper_documents import (
    DEFAULT_NORMATIVA_URL,
    DEFAULT_PLAZOS_URL,
    scrape_normativa_to_files,
    scrape_plazos_to_files,
)


LOGGER = logging.getLogger(__name__)
COURSE_URL_TEMPLATE = (
    "https://www.uhu.es/etsi/informacion-academica/informacion-comun-todos-los-titulos/"
    "guias-docentes/guias-docentes-{course}/?cursoActual=1"
)


def build_course_url(course: str) -> str:
    # La web de guias usa el curso academico en el slug de la URL.
    return COURSE_URL_TEMPLATE.format(course=course)


def parse_course_range(value: str) -> list[str]:
    # Acepta curso unico, lista por comas o rango inclusivo 2023-2024:2025-2026.
    if "," in value:
        return [part.strip() for part in value.split(",") if part.strip()]
    if ":" not in value:
        return [value.strip()]
    start_raw, end_raw = value.split(":", 1)
    start_year = int(start_raw.split("-", 1)[0])
    end_year = int(end_raw.split("-", 1)[0])
    if end_year < start_year:
        raise ValueError("El rango de cursos no puede ir hacia atras.")
    return [f"{year}-{year + 1}" for year in range(start_year, end_year + 1)]


def course_paths(output_root: Path, course: str) -> dict[str, Path]:
    # Mantiene juntas las salidas operativas de un curso para facilitar diffs
    # incrementales y backups.
    root = output_root / "courses" / course
    return {
        "root": root,
        "output": root / "guias_docentes.jsonl",
        "debug_csv": root / "guias_docentes_debug.csv",
        "meta_csv": root / "guias_docentes_catalogo.csv",
        "errors_output": root / "guias_docentes_errors.jsonl",
    }


def write_manifest(
    output_root: Path,
    guide_results: list[dict[str, Any]],
    *,
    regulations: dict[str, Any] | None = None,
    deadlines: dict[str, Any] | None = None,
) -> Path:
    # El manifiesto no contiene documentos, solo rutas y estadisticas para que
    # otras fases sepan que corpus existe y donde leerlo.
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "kind": "semantic_corpus",
        "sources": {
            "guides": guide_results,
            "regulations": regulations
            or {
                "source_page_url": DEFAULT_NORMATIVA_URL,
                "documents_total": 0,
                "errors_total": 0,
                "output": str(output_root / "regulations" / "normativa.jsonl"),
                "errors_output": str(output_root / "regulations" / "normativa_errors.jsonl"),
            },
            "deadlines": deadlines
            or {
                "source_page_url": DEFAULT_PLAZOS_URL,
                "documents_total": 0,
                "errors_total": 0,
                "output": str(output_root / "deadlines" / "plazos_interes.jsonl"),
                "errors_output": str(output_root / "deadlines" / "plazos_interes_errors.jsonl"),
            },
        },
    }
    path = output_root / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def read_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if "sources" in manifest:
        return manifest
    # Compatibilidad con manifiestos antiguos que guardaban cursos en `courses`.
    return {
        **manifest,
        "kind": manifest.get("kind") or "guias_docentes_semantic_corpus",
        "sources": {
            "guides": manifest.get("courses", []),
            "regulations": {},
            "deadlines": {},
        },
    }


def adopt_legacy_course(output_root: Path, course: str) -> dict[str, Any] | None:
    # Puente para reutilizar salidas antiguas planas y moverlas al layout por curso.
    legacy_paths = {
        "output": output_root / "guias_docentes.jsonl",
        "debug_csv": output_root / "guias_docentes_debug.csv",
        "meta_csv": output_root / "guias_docentes_catalogo.csv",
        "errors_output": output_root / "guias_docentes_errors.jsonl",
    }
    if not legacy_paths["output"].exists():
        return None
    paths = course_paths(output_root, course)
    paths["root"].mkdir(parents=True, exist_ok=True)
    copied = []
    for key, source in legacy_paths.items():
        if not source.exists():
            continue
        target = paths[key]
        if not target.exists():
            shutil.copy2(source, target)
            copied.append(str(target))
    return summarize_course_files(course, build_course_url(course), paths, copied=copied)


def summarize_course_files(
    course: str,
    base_url: str,
    paths: dict[str, Path],
    *,
    copied: list[str] | None = None,
) -> dict[str, Any]:
    document_count = _count_jsonl(paths["output"])
    error_count = _count_jsonl(paths["errors_output"])
    catalog_count = max(_count_lines(paths["meta_csv"]) - 1, 0)
    return {
        "course": course,
        "curso_academico": course,
        "base_url": base_url,
        "catalog_count": catalog_count,
        "documents_total": document_count,
        "errors_total": error_count,
        "output": str(paths["output"]),
        "debug_csv": str(paths["debug_csv"]),
        "meta_csv": str(paths["meta_csv"]),
        "errors_output": str(paths["errors_output"]),
        "course_root": str(paths["root"]),
        "copied_from_legacy": copied or [],
    }


def _count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def _count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for _ in handle)


def run_pipeline(
    *,
    courses: list[str],
    output_root: Path,
    sources: list[str] | tuple[str, ...] = ("guides", "regulations", "deadlines"),
    timeout: int,
    retries: int,
    html_timeout: int,
    html_retries: int,
    verify_ssl: bool,
    no_resume: bool,
    max_titulaciones: int | None = None,
    max_guias: int | None = None,
    max_documentos: int | None = None,
    normativa_url: str = DEFAULT_NORMATIVA_URL,
    plazos_url: str = DEFAULT_PLAZOS_URL,
    adopt_legacy_2023: bool = False,
    supplement_missing_titulaciones: bool = True,
) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    selected_sources = {source.strip() for source in sources if source.strip()}
    previous_sources = _previous_sources(output_root / "manifest.json")
    # El manifiesto se va actualizando tras cada fuente para conservar progreso
    # aunque una ejecucion larga falle a mitad.
    previous_guides = list(previous_sources.get("guides") or [])
    selected_course_set = set(courses)
    guide_results: list[dict[str, Any]]
    if "guides" in selected_sources:
        guide_results = [
            item
            for item in previous_guides
            if str(item.get("course") or item.get("curso_academico") or "") not in selected_course_set
        ]
    else:
        guide_results = previous_guides
    regulations_result: dict[str, Any] | None = previous_sources.get("regulations") if "regulations" not in selected_sources else None
    deadlines_result: dict[str, Any] | None = previous_sources.get("deadlines") if "deadlines" not in selected_sources else None
    supplemental_titulaciones: list[TitulacionListado] = []

    if "guides" in selected_sources and supplement_missing_titulaciones:
        supplemental_titulaciones = discover_reference_titulaciones(
            courses=courses,
            timeout=timeout,
            retries=retries,
            verify_ssl=verify_ssl,
        )

    if "guides" in selected_sources:
        for course in courses:
            paths = course_paths(output_root, course)
            if adopt_legacy_2023 and course == "2023-2024":
                # Evita rescrapear 2023-2024 si ya existe una extraccion legacy valida.
                adopted = adopt_legacy_course(output_root, course)
                if adopted is not None:
                    LOGGER.info("Curso %s adoptado desde salidas legacy.", course)
                    guide_results.append(adopted)
                    write_manifest(output_root, guide_results, regulations=regulations_result, deadlines=deadlines_result)
                    continue
            LOGGER.info("=== Curso %s ===", course)
            LOGGER.info("Salida: %s", paths["root"])
            client = HttpClient(timeout=timeout, retries=retries, verify_ssl=verify_ssl)
            html_client = HttpClient(timeout=html_timeout, retries=html_retries, verify_ssl=verify_ssl)
            try:
                # Cada curso se escribe incrementalmente y se resume en el manifest.
                result = scrape_course_to_files(
                    base_url=build_course_url(course),
                    output=paths["output"],
                    debug_csv=paths["debug_csv"],
                    meta_csv=paths["meta_csv"],
                    errors_output=paths["errors_output"],
                    client=client,
                    html_client=html_client,
                    max_titulaciones=max_titulaciones,
                    max_guias=max_guias,
                    no_resume=no_resume,
                    supplemental_titulaciones=supplemental_titulaciones,
                )
                result["course"] = course
                result["course_root"] = str(paths["root"])
                result["errors_total"] = _count_jsonl(paths["errors_output"])
                guide_results.append(result)
                write_manifest(output_root, guide_results, regulations=regulations_result, deadlines=deadlines_result)
            finally:
                client.close()
                html_client.close()

    if "regulations" in selected_sources:
        # Normativa y plazos comparten modelo SemanticDocument con las guias,
        # pero se guardan en subcarpetas propias.
        client = HttpClient(timeout=timeout, retries=retries, verify_ssl=verify_ssl)
        try:
            regulations_result = scrape_normativa_to_files(
                output_root=output_root,
                client=client,
                page_url=normativa_url,
                max_documentos=max_documentos,
                no_resume=no_resume,
            )
        finally:
            client.close()
        write_manifest(output_root, guide_results, regulations=regulations_result, deadlines=deadlines_result)

    if "deadlines" in selected_sources:
        client = HttpClient(timeout=timeout, retries=retries, verify_ssl=verify_ssl)
        try:
            deadlines_result = scrape_plazos_to_files(
                output_root=output_root,
                client=client,
                page_url=plazos_url,
                max_documentos=max_documentos,
                no_resume=no_resume,
            )
        finally:
            client.close()

    manifest_path = write_manifest(output_root, guide_results, regulations=regulations_result, deadlines=deadlines_result)
    return read_manifest(manifest_path)


def _previous_sources(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.exists():
        return {}
    try:
        return dict(read_manifest(manifest_path).get("sources") or {})
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("No se pudo reutilizar manifest previo %s (%s)", manifest_path, exc)
        return {}


def discover_reference_titulaciones(
    *,
    courses: list[str],
    timeout: int,
    retries: int,
    verify_ssl: bool,
) -> list[TitulacionListado]:
    # Usa el curso mas reciente como catalogo de referencia. Esto completa
    # indices historicos que omiten titulaciones vigentes sin reintroducir en
    # el curso actual planes antiguos que ya no estan publicados en su indice.
    if not courses:
        return []
    reference_course = max(courses, key=_course_start)
    url = build_course_url(reference_course)
    client = HttpClient(timeout=timeout, retries=retries, verify_ssl=verify_ssl)
    try:
        html = client.get_text(url)
        titulaciones = [item for item in parse_titulaciones_index(url, html) if item.grado_codigo]
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("No se pudo leer indice de referencia %s (%s)", url, exc)
        titulaciones = []
    finally:
        client.close()
    LOGGER.info(
        "Catalogo suplementario construido desde %s con %s titulaciones.",
        reference_course,
        len(titulaciones),
    )
    return titulaciones


def _course_start(course: str) -> int:
    try:
        return int(course.split("-", 1)[0])
    except ValueError:
        return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pipeline multi-curso para guias docentes: scraping documental y manifiesto para RAG."
    )
    parser.add_argument(
        "--courses",
        default="2023-2024:2025-2026",
        help="Curso, lista separada por comas o rango. Ej: 2023-2024:2025-2026",
    )
    parser.add_argument(
        "--sources",
        default="guides,regulations,deadlines",
        help="Fuentes separadas por comas: guides,regulations,deadlines.",
    )
    parser.add_argument("--output-root", default="data/guias_docentes", help="Raiz de salida del corpus.")
    parser.add_argument("--timeout", type=int, default=20)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--html-timeout", type=int, default=2)
    parser.add_argument("--html-retries", type=int, default=0)
    parser.add_argument("--max-titulaciones", type=int, default=None)
    parser.add_argument("--max-guias", type=int, default=None)
    parser.add_argument("--max-documentos", type=int, default=None)
    parser.add_argument("--normativa-url", default=DEFAULT_NORMATIVA_URL)
    parser.add_argument("--plazos-url", default=DEFAULT_PLAZOS_URL)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument(
        "--adopt-legacy-2023",
        action="store_true",
        help="Copia las salidas antiguas de data/guias_docentes a courses/2023-2024 si existen.",
    )
    parser.add_argument(
        "--no-supplement-missing-titulaciones",
        action="store_true",
        help="No prueba titulaciones descubiertas en otros cursos del rango.",
    )
    parser.add_argument("--insecure", action="store_true", help="Desactiva verificacion SSL.")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    courses = parse_course_range(args.courses)
    manifest = run_pipeline(
        courses=courses,
        output_root=Path(args.output_root),
        sources=[source.strip() for source in args.sources.split(",") if source.strip()],
        timeout=args.timeout,
        retries=args.retries,
        html_timeout=args.html_timeout,
        html_retries=args.html_retries,
        verify_ssl=not args.insecure,
        no_resume=args.no_resume,
        max_titulaciones=args.max_titulaciones,
        max_guias=args.max_guias,
        max_documentos=args.max_documentos,
        normativa_url=args.normativa_url,
        plazos_url=args.plazos_url,
        adopt_legacy_2023=args.adopt_legacy_2023,
        supplement_missing_titulaciones=not args.no_supplement_missing_titulaciones,
    )
    LOGGER.info("Pipeline completada: %s", json.dumps(manifest.get("sources", {}), ensure_ascii=False))


if __name__ == "__main__":
    main()
