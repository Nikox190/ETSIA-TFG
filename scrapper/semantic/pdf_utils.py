from __future__ import annotations

# Extraccion de texto PDF y segmentacion simple en secciones semanticas.
# Da soporte tanto a guias PDF como a normativa/plazos descargados en PDF,
# devolviendo texto limpio y secciones aproximadas por encabezados.

import io
import logging
from typing import Any

from scrapper.semantic.models import DocumentType, SemanticDocument
from scrapper.semantic.normalizer import clean_text, content_hash, normalize_heading


LOGGER = logging.getLogger(__name__)


def extract_pdf_text(pdf_bytes: bytes) -> str:
    errors: list[str] = []
    # Se prueban dos motores porque los PDFs institucionales varian mucho.
    try:
        return _extract_with_pdfplumber(pdf_bytes)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"pdfplumber: {exc}")
        LOGGER.debug("pdfplumber fallo: %s", exc)
    try:
        return _extract_with_pymupdf(pdf_bytes)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"pymupdf: {exc}")
        LOGGER.debug("pymupdf fallo: %s", exc)
    raise RuntimeError("No se pudo extraer texto PDF. " + " | ".join(errors))


def parse_pdf_semantic_document(
    pdf_bytes: bytes,
    *,
    title: str,
    source_url: str,
    source_page_url: str | None,
    document_type: DocumentType,
    metadata_json: dict[str, Any] | None = None,
) -> SemanticDocument:
    # Convierte cualquier PDF documental al modelo generico SemanticDocument.
    text = clean_text(extract_pdf_text(pdf_bytes))
    if not text:
        raise ValueError(f"El PDF no contiene texto extraible: {source_url}")
    metadata = dict(metadata_json or {})
    metadata.update({"content_hash": content_hash(source_url, text), "parser": "pdf"})
    return SemanticDocument(
        document_id=content_hash(document_type, source_url, metadata.get("content_hash")),
        document_type=document_type,
        title=title,
        source_url=source_url,
        source_page_url=source_page_url,
        fuente_tipo="pdf",
        text=text,
        sections=split_pdf_sections(text),
        metadata_json=metadata,
    )


def split_pdf_sections(text: str) -> dict[str, str]:
    # Los PDFs no siempre exponen estructura; se usa una heuristica de lineas
    # que parecen encabezados para producir secciones utiles para retrieval.
    sections: dict[str, list[str]] = {}
    current = "Contenido"
    sections[current] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if looks_like_heading(stripped):
            current = normalize_heading(stripped)
            sections.setdefault(current, [])
        else:
            sections.setdefault(current, []).append(stripped)
    return {heading: clean_text("\n".join(parts)) for heading, parts in sections.items() if clean_text("\n".join(parts))}


def looks_like_heading(line: str) -> bool:
    # Heuristica conservadora: titulos cortos con palabras academicas/normativas
    # o lineas completas en mayusculas.
    if len(line) > 110:
        return False
    lowered = line.lower()
    keywords = (
        "datos basicos",
        "datos básicos",
        "requisitos",
        "recomendaciones",
        "objetivos",
        "competencias",
        "contenidos",
        "metodologias",
        "metodologías",
        "evaluacion",
        "evaluación",
        "bibliografia",
        "bibliografía",
        "organizacion docente",
        "organización docente",
        "articulo",
        "artículo",
        "capitulo",
        "capítulo",
        "disposicion",
        "disposición",
        "anexo",
        "plazos",
        "matricula",
        "matrícula",
    )
    return any(keyword in lowered for keyword in keywords) or (line.isupper() and len(line) > 4)


def _extract_with_pdfplumber(pdf_bytes: bytes) -> str:
    # pdfplumber suele ir bien en PDFs con layout tabular o columnas sencillas.
    try:
        import pdfplumber
    except ModuleNotFoundError as exc:
        from scrapper.semantic.normalizer import dependency_error

        raise dependency_error("pdfplumber", "pdfplumber") from exc
    parts = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            parts.append(page.extract_text(x_tolerance=1, y_tolerance=3) or "")
    return clean_text("\n".join(parts))


def _extract_with_pymupdf(pdf_bytes: bytes) -> str:
    # PyMuPDF funciona como respaldo cuando pdfplumber no puede abrir/leer el PDF.
    try:
        import fitz
    except ModuleNotFoundError as exc:
        from scrapper.semantic.normalizer import dependency_error

        raise dependency_error("pymupdf", "pymupdf") from exc
    parts = []
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        for page in doc:
            parts.append(page.get_text("text"))
    return clean_text("\n".join(parts))
