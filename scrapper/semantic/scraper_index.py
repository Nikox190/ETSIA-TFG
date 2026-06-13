from __future__ import annotations

# Parser del indice de guias docentes: detecta curso academico y listados de titulaciones.
# Es la primera fase del scraping de guias: desde una pagina general obtiene
# enlaces a listados por titulacion, que despues procesa scraper_listados.py.

import logging
import re
from dataclasses import dataclass
from urllib.parse import parse_qs, urlencode, urljoin, urlparse

from scrapper.semantic.normalizer import absolute_url, clean_text, infer_tipo_titulacion


LOGGER = logging.getLogger(__name__)


@dataclass(slots=True, frozen=True)
class TitulacionListado:
    # Enlace a la pagina donde una titulacion lista sus asignaturas/guias.
    nombre: str
    tipo_titulacion: str | None
    listado_url: str
    grado_codigo: str | None = None


def _soup(html: str):
    try:
        from bs4 import BeautifulSoup
    except ModuleNotFoundError as exc:
        from scrapper.semantic.normalizer import dependency_error

        raise dependency_error("beautifulsoup4", "beautifulsoup4") from exc
    return BeautifulSoup(html, "html.parser")


def parse_curso_academico(base_url: str, html: str) -> str:
    # La web a veces muestra el curso en el texto y otras solo en el slug.
    soup = _soup(html)
    text = soup.get_text("\n", strip=True)
    match = re.search(r"Curso\s+(\d{4})\s*[-/]\s*(\d{4})", text, flags=re.IGNORECASE)
    if match:
        return f"{match.group(1)}-{match.group(2)}"
    match = re.search(r"guias-docentes-(\d{4})-(\d{4})", base_url, flags=re.IGNORECASE)
    if match:
        return f"{match.group(1)}-{match.group(2)}"
    return "desconocido"


def parse_titulaciones_index(base_url: str, html: str) -> list[TitulacionListado]:
    # Se filtran enlaces que parecen listados de guias y cuyo texto identifica
    # una titulacion real, evitando menus u otros enlaces de la pagina.
    soup = _soup(html)
    titulaciones: list[TitulacionListado] = []
    for anchor in soup.find_all("a", href=True):
        label = clean_text(anchor.get_text(" ", strip=True))
        if not label:
            continue
        href = absolute_url(base_url, anchor.get("href"))
        if not href:
            continue
        parsed = urlparse(href)
        query = parse_qs(parsed.query)
        if "listado-guias" not in parsed.path and "grado" not in query:
            continue
        if not any(token in label.lower() for token in ("grado", "máster", "master")):
            continue
        grado_codigo = query.get("grado", [None])[0]
        titulaciones.append(
            TitulacionListado(
                nombre=label,
                tipo_titulacion=infer_tipo_titulacion(label),
                listado_url=href,
                grado_codigo=grado_codigo,
            )
        )

    seen = set()
    deduped: list[TitulacionListado] = []
    for item in titulaciones:
        # Una misma titulacion puede aparecer varias veces en navegacion/contenido.
        key = item.listado_url
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    LOGGER.info("Detectadas %s titulaciones con listado", len(deduped))
    return deduped


def supplement_titulaciones_for_course(
    base_url: str,
    curso_academico: str,
    discovered: list[TitulacionListado],
    candidates: list[TitulacionListado],
) -> list[TitulacionListado]:
    # Algunas paginas historicas no enlazan todas las titulaciones aunque sus
    # listados existan si se accede por codigo `grado`. Se completa el catalogo
    # con titulaciones descubiertas en otros cursos y se apunta al curso objetivo.
    if not candidates:
        return discovered
    output = list(discovered)
    seen_codes = {item.grado_codigo for item in discovered if item.grado_codigo}
    seen_names = {clean_text(item.nombre).casefold() for item in discovered}
    for candidate in candidates:
        if not candidate.grado_codigo:
            continue
        name_key = clean_text(candidate.nombre).casefold()
        if candidate.grado_codigo in seen_codes or name_key in seen_names:
            continue
        output.append(
            TitulacionListado(
                nombre=candidate.nombre,
                tipo_titulacion=candidate.tipo_titulacion,
                listado_url=build_listado_url_for_course(base_url, curso_academico, candidate.grado_codigo),
                grado_codigo=candidate.grado_codigo,
            )
        )
        seen_codes.add(candidate.grado_codigo)
        seen_names.add(name_key)
    if len(output) != len(discovered):
        LOGGER.info(
            "Catalogo suplementado: %s titulaciones visibles + %s candidatas = %s",
            len(discovered),
            len(output) - len(discovered),
            len(output),
        )
    return output


def build_listado_url_for_course(base_url: str, curso_academico: str, grado_codigo: str) -> str:
    start_year = _course_start_year(curso_academico)
    parsed = urlparse(base_url)
    base_without_query = parsed._replace(query="", fragment="").geturl()
    base_root = base_without_query if base_without_query.endswith("/") else f"{base_without_query}/"
    query = urlencode({"grado": grado_codigo, "curso": start_year, "cursoActual": "1"})
    return urljoin(base_root, f"listado-guias/?{query}")


def _course_start_year(curso_academico: str) -> str:
    match = re.search(r"\b(20\d{2})\s*[-/]\s*(?:20)?\d{2}\b", curso_academico)
    if match:
        return match.group(1)
    return curso_academico.split("-", 1)[0].strip()
