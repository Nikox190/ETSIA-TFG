from __future__ import annotations

# Parser HTML de una guia docente individual.
# Limpia navegacion, extrae titulo, texto completo y secciones.
# Devuelve GuiaDocenteDocumento, el mismo contrato que el parser PDF, para que
# exporter/chunking no dependan del formato original de la guia.

import logging

from scrapper.semantic.models import GuiaDocenteDocumento, GuiaDocenteMeta
from scrapper.semantic.normalizer import clean_text, content_hash, normalize_heading


LOGGER = logging.getLogger(__name__)
NOISE_SELECTORS = [
    "script",
    "style",
    "noscript",
    "nav",
    "header",
    "footer",
    "aside",
    "form",
    ".breadcrumb",
    ".breadcrumbs",
    ".menu",
    ".navigation",
    ".widget",
    "#sidebar",
    "#comments",
]


def _soup(html: str):
    try:
        from bs4 import BeautifulSoup
    except ModuleNotFoundError as exc:
        from scrapper.semantic.normalizer import dependency_error

        raise dependency_error("beautifulsoup4", "beautifulsoup4") from exc
    return BeautifulSoup(html, "html.parser")


def parse_guia_html(html: str, meta: GuiaDocenteMeta, source_url: str) -> GuiaDocenteDocumento:
    soup = _soup(html)
    # Se eliminan bloques de navegacion/plantilla antes de medir contenido y
    # extraer secciones, porque suelen dominar el texto visible.
    for selector in NOISE_SELECTORS:
        for node in soup.select(selector):
            node.decompose()

    content = _select_main_content(soup)
    title = _detect_title(content, soup, meta)
    sections = _extract_sections(content)
    text = clean_text(content.get_text("\n", strip=True))
    if not text:
        raise ValueError(f"No se pudo extraer texto HTML sustantivo de {source_url}")

    metadata = dict(meta.metadata_json)
    # Se conserva la fila catalogo original y se anade hash/parser para auditoria.
    metadata.update(
        {
            "html_url": meta.html_url,
            "pdf_url": meta.pdf_url,
            "content_hash": content_hash(source_url, text),
            "parser": "html",
        }
    )

    return GuiaDocenteDocumento(
        titulacion_nombre=meta.titulacion_nombre,
        tipo_titulacion=meta.tipo_titulacion,
        curso_academico=meta.curso_academico,
        curso_bloque=meta.curso_bloque,
        codigo_asignatura=meta.codigo_asignatura,
        nombre_asignatura=meta.nombre_asignatura,
        creditos=meta.creditos,
        cuatrimestre=meta.cuatrimestre,
        caracter=meta.caracter,
        fuente_tipo="html",
        source_url=source_url,
        titulo_documento=title,
        texto_completo_limpio=text,
        secciones=sections,
        metadata_json=metadata,
    )


def _select_main_content(soup):
    # Se elige el bloque con mas texto util para evitar menus y columnas laterales.
    selectors = [
        "main",
        "article",
        ".entry-content",
        ".post-content",
        ".content",
        "#content",
        "#main",
    ]
    candidates = [node for selector in selectors for node in soup.select(selector)]
    candidates = [node for node in candidates if len(clean_text(node.get_text("\n", strip=True))) > 200]
    if candidates:
        return max(candidates, key=lambda node: len(node.get_text(" ", strip=True)))
    return soup.body or soup


def _detect_title(content, soup, meta: GuiaDocenteMeta) -> str:
    # Orden de confianza: encabezados del contenido, primera linea, <title>,
    # y finalmente un titulo sintetico con codigo/nombre.
    for selector in ("h1", "h2", "h3"):
        node = content.select_one(selector) if hasattr(content, "select_one") else None
        if node:
            title = clean_text(node.get_text(" ", strip=True))
            if _is_good_title(title):
                return title
    lines = clean_text(content.get_text("\n", strip=True)).splitlines()
    if lines and _is_good_title(lines[0]):
        return lines[0]
    node = soup.select_one("title") if hasattr(soup, "select_one") else None
    if node:
        title = clean_text(node.get_text(" ", strip=True))
        if _is_good_title(title):
            return title
    return f"Guia docente - {meta.codigo_asignatura} - {meta.nombre_asignatura}"


def _is_good_title(title: str) -> bool:
    if not title or len(title) < 8:
        return False
    lowered = title.lower()
    if lowered in {"- etsi, uhu", "etsi, uhu", "listado de guías"}:
        return False
    return True


def _extract_sections(content) -> dict[str, str]:
    # Segmentacion ligera por encabezados HTML. No interpreta semantica, solo
    # conserva bloques textuales para chunking y retrieval.
    sections: dict[str, list[str]] = {}
    current_heading: str | None = None
    current_parts: list[str] = []

    for node in content.find_all(["h1", "h2", "h3", "h4", "p", "li", "table"]):
        if node.name in {"h1", "h2", "h3", "h4"}:
            if current_heading and current_parts:
                sections[current_heading] = current_parts
            current_heading = normalize_heading(node.get_text(" ", strip=True))
            current_parts = []
            continue
        text = clean_text(node.get_text(" ", strip=True))
        if not text:
            continue
        if current_heading is None:
            current_heading = "Contenido"
        current_parts.append(text)

    if current_heading and current_parts:
        sections[current_heading] = current_parts
    return {heading: clean_text("\n".join(parts)) for heading, parts in sections.items()}
