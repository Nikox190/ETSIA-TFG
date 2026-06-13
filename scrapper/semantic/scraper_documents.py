from __future__ import annotations

# Scraper de documentos institucionales no docentes: normativa y plazos.
# Descubre enlaces, sigue subpaginas relevantes y normaliza HTML/PDF a JSONL.
# Comparte el modelo SemanticDocument con las guias para que normativa y plazos
# entren en el mismo chunking e indice ChromaDB.

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urldefrag, urlparse

from bs4 import BeautifulSoup
from bs4.element import Tag

from scrapper.semantic.http_client import HttpClient
from scrapper.semantic.models import DocumentType, SemanticDocument
from scrapper.semantic.normalizer import absolute_url, clean_text, content_hash, is_probable_pdf_url
from scrapper.semantic.pdf_utils import parse_pdf_semantic_document, split_pdf_sections


LOGGER = logging.getLogger(__name__)
DEFAULT_NORMATIVA_URL = "https://www.uhu.es/etsi/estudiantes-2/normativa/"
DEFAULT_PLAZOS_URL = "https://www.uhu.es/etsi/estudiantes-2/plazos-de-interes/"


@dataclass(slots=True, frozen=True)
class DocumentLink:
    # Candidato descubierto en una pagina documental. Conserva categoria,
    # pagina origen y curso academico inferido para enriquecer metadatos.
    url: str
    title: str
    category: str | None
    link_text: str
    source_page_url: str
    document_type: DocumentType
    curso_academico: str | None = None


def discover_document_links(page_url: str, client: HttpClient, source_type: DocumentType) -> list[DocumentLink]:
    # Primera pasada: obtener enlaces directos de la pagina principal y, si
    # apuntan a subpaginas internas, abrirlas para buscar PDFs finales.
    html = client.get_text(page_url)
    soup = BeautifulSoup(html, "html.parser")
    main = _main_content(soup)
    direct_links = _links_from_content(main, page_url, source_type=source_type, source_page_url=page_url)
    output: list[DocumentLink] = []
    seen_urls: set[str] = set()

    for link in direct_links:
        normalized = normalize_document_url(link.url)
        if normalized in seen_urls:
            continue
        seen_urls.add(normalized)
        if is_probable_pdf_url(link.url):
            output.append(link)
            continue
        # Para paginas intermedias se baja un nivel y se prefieren PDFs finales.
        if source_type == "normativa" and not _is_internal_relevant_link(page_url, link.url):
            continue
        if source_type == "plazo_interes" and not _is_internal_relevant_link(page_url, link.url):
            continue
        try:
            sub_html = client.get_text(link.url)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("No se pudo abrir subpagina documental %s: %s", link.url, exc)
            continue
        sub_soup = BeautifulSoup(sub_html, "html.parser")
        sub_main = _main_content(sub_soup)
        nested = _links_from_content(
            sub_main,
            link.url,
            source_type=source_type,
            source_page_url=page_url,
            inherited_category=link.category or link.link_text,
            curso_academico=link.curso_academico,
        )
        pdfs = [item for item in nested if is_probable_pdf_url(item.url)]
        if pdfs:
            # Si la subpagina contiene PDFs, esos son los documentos finales
            # preferidos frente al HTML contenedor.
            for nested_link in pdfs:
                nested_url = normalize_document_url(nested_link.url)
                if nested_url not in seen_urls:
                    seen_urls.add(nested_url)
                    output.append(nested_link)
        else:
            output.append(link)
    return output


def scrape_document_page_to_jsonl(
    *,
    page_url: str,
    output: str | Path,
    errors_output: str | Path,
    client: HttpClient,
    source_type: DocumentType,
    max_documentos: int | None = None,
    no_resume: bool = False,
) -> dict[str, Any]:
    # Descubre, descarga y serializa una familia documental completa. A diferencia
    # de guias, aqui se reescribe el JSONL entero para la pagina procesada.
    output_path = Path(output)
    errors_path = Path(errors_output)
    if no_resume:
        for path in (output_path, errors_path):
            if path.exists():
                path.unlink()

    links = discover_document_links(page_url, client, source_type)
    if max_documentos is not None:
        links = links[:max_documentos]

    documents: list[SemanticDocument] = []
    errors: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    seen_hashes: set[str] = set()
    for link in links:
        normalized_url = normalize_document_url(link.url)
        if normalized_url in seen_urls:
            continue
        seen_urls.add(normalized_url)
        try:
            document = _scrape_link(link, client)
            doc_hash = str(document.metadata_json.get("content_hash") or "")
            # Evita indexar dos enlaces distintos que apunten al mismo contenido.
            if doc_hash and doc_hash in seen_hashes:
                continue
            seen_hashes.add(doc_hash)
            documents.append(document)
        except Exception as exc:  # noqa: BLE001
            errors.append(
                {
                    "document_type": source_type,
                    "source_page_url": page_url,
                    "url": link.url,
                    "title": link.title,
                    "category": link.category,
                    "error": str(exc),
                }
            )

    write_semantic_jsonl(output_path, [document.to_dict() for document in documents])
    write_semantic_jsonl(errors_path, errors)
    return {
        "source_page_url": page_url,
        "candidate_links": len(links),
        "documents_total": len(documents),
        "errors_total": len(errors),
        "output": str(output_path),
        "errors_output": str(errors_path),
        "titles": [document.title for document in documents[:10]],
    }


def scrape_normativa_to_files(
    *,
    output_root: str | Path,
    client: HttpClient,
    page_url: str = DEFAULT_NORMATIVA_URL,
    max_documentos: int | None = None,
    no_resume: bool = False,
) -> dict[str, Any]:
    root = Path(output_root) / "regulations"
    return scrape_document_page_to_jsonl(
        page_url=page_url,
        output=root / "normativa.jsonl",
        errors_output=root / "normativa_errors.jsonl",
        client=client,
        source_type="normativa",
        max_documentos=max_documentos,
        no_resume=no_resume,
    )


def scrape_plazos_to_files(
    *,
    output_root: str | Path,
    client: HttpClient,
    page_url: str = DEFAULT_PLAZOS_URL,
    max_documentos: int | None = None,
    no_resume: bool = False,
) -> dict[str, Any]:
    root = Path(output_root) / "deadlines"
    return scrape_document_page_to_jsonl(
        page_url=page_url,
        output=root / "plazos_interes.jsonl",
        errors_output=root / "plazos_interes_errors.jsonl",
        client=client,
        source_type="plazo_interes",
        max_documentos=max_documentos,
        no_resume=no_resume,
    )


def write_semantic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def normalize_document_url(url: str) -> str:
    # Los fragmentos no cambian el documento descargado; quitarlos mejora dedupe.
    clean_url, _fragment = urldefrag(url)
    return clean_url.rstrip("/")


def _scrape_link(link: DocumentLink, client: HttpClient) -> SemanticDocument:
    # Normaliza PDF y HTML al mismo modelo de documento semantico.
    metadata = {
        "category": link.category,
        "link_text": link.link_text,
    }
    if link.curso_academico:
        metadata["curso_academico"] = link.curso_academico
    if is_probable_pdf_url(link.url):
        return parse_pdf_semantic_document(
            client.get_bytes(link.url),
            title=link.title,
            source_url=link.url,
            source_page_url=link.source_page_url,
            document_type=link.document_type,
            metadata_json=metadata,
        )
    html = client.get_text(link.url)
    text = _html_text(html)
    if not text:
        raise ValueError(f"La pagina no contiene texto extraible: {link.url}")
    metadata.update({"content_hash": content_hash(link.url, text), "parser": "html"})
    return SemanticDocument(
        document_id=content_hash(link.document_type, link.url, metadata["content_hash"]),
        document_type=link.document_type,
        title=link.title,
        source_url=link.url,
        source_page_url=link.source_page_url,
        fuente_tipo="html",
        text=text,
        sections=split_pdf_sections(text),
        metadata_json=metadata,
    )


def _html_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    main = _main_content(soup)
    for unwanted in main.select("script, style, nav, footer, aside, form"):
        unwanted.decompose()
    return clean_text(main.get_text("\n", strip=True))


def _main_content(soup: BeautifulSoup) -> Tag:
    # Intenta aislar el contenido principal de la pagina institucional.
    for selector in ("main", "article", ".entry-content", ".post-content", "#content"):
        node = soup.select_one(selector)
        if isinstance(node, Tag):
            return _trim_after_latest(node)
    h1 = soup.find("h1")
    if isinstance(h1, Tag) and h1.parent and isinstance(h1.parent, Tag):
        return _trim_after_latest(h1.parent)
    body = soup.body
    return _trim_after_latest(body if isinstance(body, Tag) else soup)


def _trim_after_latest(node: Tag) -> Tag:
    # Algunas paginas anaden bloques de noticias al final; se recortan para no
    # contaminar el corpus documental.
    clone = BeautifulSoup(str(node), "html.parser")
    root = clone.find()
    if not isinstance(root, Tag):
        return node
    for heading in root.find_all(["h2", "h3", "h4"]):
        if "lo ultimo" in _normalize_label(heading.get_text(" ", strip=True)):
            for sibling in list(heading.find_all_next()):
                sibling.decompose()
            heading.decompose()
            break
    return root


def _links_from_content(
    main: Tag,
    page_url: str,
    *,
    source_type: DocumentType,
    source_page_url: str,
    inherited_category: str | None = None,
    curso_academico: str | None = None,
) -> list[DocumentLink]:
    # Recorre el contenido en orden para asociar cada enlace con el ultimo
    # encabezado/categoria encontrado cerca de el.
    links: list[DocumentLink] = []
    current_category = inherited_category
    for element in main.descendants:
        if not isinstance(element, Tag):
            continue
        if element.name in {"h2", "h3", "h4", "strong", "p"}:
            text = clean_text(element.get_text(" ", strip=True))
            if text and len(text) <= 120 and not element.find("a"):
                current_category = text
        if element.name != "a":
            continue
        href = absolute_url(page_url, element.get("href"))
        if not href:
            continue
        text = clean_text(element.get_text(" ", strip=True))
        if not text:
            continue
        detected_course = curso_academico or _extract_course(text) or _extract_course(href)
        category = current_category
        if source_type == "plazo_interes" and detected_course:
            category = "Curso academico"
        title = text
        links.append(
            DocumentLink(
                url=href,
                title=title,
                category=category,
                link_text=text,
                source_page_url=source_page_url,
                document_type=source_type,
                curso_academico=detected_course,
            )
        )
    return links


def _extract_course(value: str) -> str | None:
    match = re.search(r"(20\d{2})\s*[-/]\s*(20\d{2})", value)
    if not match:
        return None
    return f"{match.group(1)}-{match.group(2)}"


def _is_internal_relevant_link(page_url: str, url: str) -> bool:
    # Se permiten enlaces internos de UHU y se excluyen rutas sociales/noticias.
    base = urlparse(page_url)
    target = urlparse(url)
    return target.netloc in {"", base.netloc, "www.uhu.es", "uhu.es"} and not _looks_like_news_or_nav(url)


def _looks_like_news_or_nav(url: str) -> bool:
    normalized = _normalize_label(url)
    blocked = (
        "/category/",
        "/tag/",
        "/author/",
        "etsi-news",
        "noticia",
        "news",
        "facebook",
        "twitter",
        "instagram",
        "linkedin",
    )
    return any(marker in normalized for marker in blocked)


def _normalize_label(value: str) -> str:
    import unicodedata

    normalized = unicodedata.normalize("NFKD", value.lower())
    normalized = "".join(char for char in normalized if not unicodedata.combining(char))
    return re.sub(r"\s+", " ", normalized).strip()
