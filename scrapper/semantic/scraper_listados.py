from __future__ import annotations

# Parser de paginas de listado de guias por titulacion.
# Convierte tablas o enlaces sueltos en metadatos de guias extraibles.
# No descarga la guia en si: solo identifica codigo, nombre, curso, creditos y
# URLs posibles para que semantic.main decida despues HTML/PDF.

import logging
from collections.abc import Iterable
from urllib.parse import parse_qs, urlencode, urljoin, urlparse

from scrapper.semantic.models import GuiaDocenteMeta
from scrapper.semantic.normalizer import absolute_url, clean_text, infer_tipo_titulacion, is_probable_pdf_url
from scrapper.semantic.scraper_index import TitulacionListado


LOGGER = logging.getLogger(__name__)


def _soup(html: str):
    try:
        from bs4 import BeautifulSoup
    except ModuleNotFoundError as exc:
        from scrapper.semantic.normalizer import dependency_error

        raise dependency_error("beautifulsoup4", "beautifulsoup4") from exc
    return BeautifulSoup(html, "html.parser")


def parse_listado_guias(
    listado_url: str,
    html: str,
    titulacion: TitulacionListado | None,
    curso_academico: str,
) -> list[GuiaDocenteMeta]:
    # La mayor parte de listados son tablas agrupadas por encabezados de curso;
    # se conserva ese bloque como metadato contextual.
    soup = _soup(html)
    titulacion_nombre = _detect_titulacion_nombre(soup, titulacion)
    tipo_titulacion = titulacion.tipo_titulacion if titulacion else infer_tipo_titulacion(titulacion_nombre)
    metas: list[GuiaDocenteMeta] = []

    current_course_block: str | None = None
    for element in soup.find_all(["h2", "h3", "h4", "table"]):
        if element.name in {"h2", "h3", "h4"}:
            heading = clean_text(element.get_text(" ", strip=True))
            if "curso" in heading.lower():
                current_course_block = heading
            continue
        if element.name != "table":
            continue
        metas.extend(
            _parse_table(
                base_url=listado_url,
                table=element,
                titulacion_nombre=titulacion_nombre,
                tipo_titulacion=tipo_titulacion,
                curso_academico=curso_academico,
                curso_bloque=current_course_block,
                listado_url=listado_url,
            )
        )

    if not metas:
        # Algunos listados antiguos no usan tablas y solo exponen enlaces por asignatura.
        metas.extend(
            _parse_loose_subject_rows(
                base_url=listado_url,
                soup=soup,
                titulacion_nombre=titulacion_nombre,
                tipo_titulacion=tipo_titulacion,
                curso_academico=curso_academico,
                listado_url=listado_url,
            )
        )

    LOGGER.info("%s guias detectadas en %s", len(metas), listado_url)
    return _dedupe_metas(metas)


def _detect_titulacion_nombre(soup, titulacion: TitulacionListado | None) -> str:
    # Si el indice ya nos dio la titulacion, se usa esa version canonica.
    # El fallback permite probar el parser directamente con una pagina suelta.
    if titulacion:
        return titulacion.nombre
    for selector in ("h1", "h2", ".entry-title", "main h1"):
        node = soup.select_one(selector)
        if node:
            text = clean_text(node.get_text(" ", strip=True))
            if text and "listado" not in text.lower():
                return text
    return "Titulacion desconocida"


def _parse_table(
    *,
    base_url: str,
    table,
    titulacion_nombre: str,
    tipo_titulacion: str | None,
    curso_academico: str,
    curso_bloque: str | None,
    listado_url: str,
) -> list[GuiaDocenteMeta]:
    # Parser principal para listados modernos: extrae valores por cabecera para
    # soportar variaciones en el orden de columnas.
    rows = table.find_all("tr")
    if not rows:
        return []
    header_cells = rows[0].find_all(["th", "td"])
    headers = [clean_text(cell.get_text(" ", strip=True)).lower() for cell in header_cells]
    if not any("codigo" in h or "código" in h for h in headers):
        return []

    output: list[GuiaDocenteMeta] = []
    for row in rows[1:]:
        cells = row.find_all(["td", "th"])
        if len(cells) < 2:
            continue
        values = [clean_text(cell.get_text(" ", strip=True)) for cell in cells]
        links_by_cell = [[absolute_url(base_url, a.get("href")) for a in cell.find_all("a", href=True)] for cell in cells]
        link_flat = [url for urls in links_by_cell for url in urls if url]

        codigo = _cell_by_header(headers, values, ("codigo", "código")) or _first_code(values)
        # Codigo y nombre son el minimo para que la guia sea recuperable y
        # relacionable con el corpus/entidades.
        nombre = _cell_by_header(headers, values, ("asignatura", "materia", "nombre"))
        if not codigo or not nombre:
            continue
        html_url = _select_html_url(link_flat) or _build_html_url_if_legacy_available(
            base_url,
            curso_academico,
            codigo,
            headers,
            cells,
        )
        pdf_url = _select_pdf_url(link_flat) or _link_from_header(headers, links_by_cell, ("pdf", "descargar"))
        output.append(
            GuiaDocenteMeta(
                titulacion_nombre=titulacion_nombre,
                tipo_titulacion=tipo_titulacion,
                curso_academico=curso_academico,
                curso_bloque=curso_bloque,
                codigo_asignatura=codigo,
                nombre_asignatura=nombre,
                creditos=_cell_by_header(headers, values, ("creditos", "créditos")),
                cuatrimestre=_cell_by_header(headers, values, ("cuatrimestre", "semestre")),
                caracter=_cell_by_header(headers, values, ("caracter", "carácter")),
                html_url=html_url,
                pdf_url=pdf_url,
                listado_url=listado_url,
                metadata_json={"row_text": values, "links": link_flat},
            )
        )
    return output


def _parse_loose_subject_rows(
    *,
    base_url: str,
    soup,
    titulacion_nombre: str,
    tipo_titulacion: str | None,
    curso_academico: str,
    listado_url: str,
) -> list[GuiaDocenteMeta]:
    # Fallback para listados legacy donde cada asignatura aparece como enlace
    # suelto con el codigo en query string.
    output: list[GuiaDocenteMeta] = []
    for anchor in soup.find_all("a", href=True):
        href = absolute_url(base_url, anchor.get("href"))
        if not href:
            continue
        query = parse_qs(urlparse(href).query)
        codigo = query.get("codigo", [None])[0]
        if not codigo:
            continue
        label = clean_text(anchor.get_text(" ", strip=True))
        output.append(
            GuiaDocenteMeta(
                titulacion_nombre=titulacion_nombre,
                tipo_titulacion=tipo_titulacion,
                curso_academico=curso_academico,
                curso_bloque=None,
                codigo_asignatura=codigo,
                nombre_asignatura=label or codigo,
                creditos=None,
                cuatrimestre=None,
                caracter=None,
                html_url=href if not is_probable_pdf_url(href) else None,
                pdf_url=href if is_probable_pdf_url(href) else None,
                listado_url=listado_url,
                metadata_json={"loose_anchor_text": label},
            )
        )
    return output


def _cell_by_header(headers: list[str], values: list[str], names: Iterable[str]) -> str | None:
    wanted = tuple(name.lower() for name in names)
    for index, header in enumerate(headers):
        if any(name in header for name in wanted) and index < len(values):
            return values[index] or None
    return None


def _first_code(values: list[str]) -> str | None:
    for value in values:
        stripped = value.strip()
        if stripped.isdigit() and len(stripped) >= 5:
            return stripped
    return None


def _select_html_url(urls: list[str]) -> str | None:
    # Se prefieren enlaces claramente HTML porque suelen extraerse mejor que PDFs.
    for url in urls:
        lowered = url.lower()
        if "guia_" in lowered and "codigo=" in lowered and not is_probable_pdf_url(url):
            return url
        if "get-html.php" in lowered and "codigo=" in lowered:
            return url
    for url in urls:
        lowered = url.lower()
        if "html" in lowered or "ver" in lowered:
            return url
    return None


def _select_pdf_url(urls: list[str]) -> str | None:
    for url in urls:
        if is_probable_pdf_url(url):
            return url
    return None


def _link_from_header(
    headers: list[str],
    links_by_cell: list[list[str | None]],
    names: Iterable[str],
) -> str | None:
    wanted = tuple(name.lower() for name in names)
    for index, header in enumerate(headers):
        if not any(name in header for name in wanted):
            continue
        if index >= len(links_by_cell):
            continue
        for link in links_by_cell[index]:
            if link:
                return link
    return None


def _build_html_url(listado_url: str, curso_academico: str, codigo: str) -> str | None:
    # Algunos listados antiguos indican que existe HTML pero no exponen href
    # directo; esta reconstruccion replica el patron historico de la web.
    if "-" not in curso_academico:
        return None
    start, end = curso_academico.split("-", 1)
    if len(start) < 4 or len(end) < 4:
        return None
    guia_slug = f"guia_{start[-2:]}{end[-2:]}/"
    return urljoin(listado_url, f"{guia_slug}?{urlencode({'codigo': codigo})}")


def _build_html_url_if_legacy_available(
    listado_url: str,
    curso_academico: str,
    codigo: str,
    headers: list[str],
    cells,
) -> str | None:
    html_index = None
    for index, header in enumerate(headers):
        if "html" in header:
            html_index = index
            break
    if html_index is None or html_index >= len(cells):
        return None
    cell = cells[html_index]
    text = clean_text(cell.get_text(" ", strip=True)).lower()
    if "no disponible" in text:
        return None
    if not cell.find("a"):
        return None
    return _build_html_url(listado_url, curso_academico, codigo)


def _dedupe_metas(items: list[GuiaDocenteMeta]) -> list[GuiaDocenteMeta]:
    # Deduplica dentro de un listado sin colapsar asignaturas distintas que
    # compartan nombre pero tengan codigo o URL diferente.
    seen = set()
    output = []
    for item in items:
        key = (item.codigo_asignatura, item.html_url, item.pdf_url)
        if key in seen:
            continue
        seen.add(key)
        output.append(item)
    return output
