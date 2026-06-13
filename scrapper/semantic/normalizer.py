from __future__ import annotations

# Utilidades de normalizacion y deduplicacion compartidas por los scrapers semanticos.
# Reune pequenas operaciones de limpieza para que todos los parsers produzcan
# texto y claves comparables aunque la web mezcle HTML, PDFs y grafias distintas.

import hashlib
import logging
import re
import time
import unicodedata
from collections.abc import Iterable
from typing import Callable, TypeVar
from urllib.parse import urljoin, urlparse


LOGGER = logging.getLogger(__name__)
T = TypeVar("T")


SPACE_RE = re.compile(r"[ \t\r\f\v]+")
BLANK_LINES_RE = re.compile(r"\n{3,}")


def clean_text(value: str) -> str:
    # Normaliza espacios y saltos de linea conservando separacion entre bloques.
    value = unicodedata.normalize("NFKC", value or "")
    value = value.replace("\xa0", " ")
    value = SPACE_RE.sub(" ", value)
    lines = [line.strip() for line in value.splitlines()]
    value = "\n".join(line for line in lines if line)
    return BLANK_LINES_RE.sub("\n\n", value).strip()


def normalize_heading(value: str) -> str:
    value = clean_text(value).strip(" .:-")
    return value or "Sin titulo"


def normalize_course_label(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = clean_text(value)
    return cleaned or None


def infer_tipo_titulacion(nombre: str) -> str | None:
    # Clasificacion simple para enriquecer metadatos sin depender de tablas externas.
    lowered = remove_accents(nombre).lower()
    if "master" in lowered or "máster" in nombre.lower():
        return "master"
    if "doble grado" in lowered:
        return "doble_grado"
    if "grado" in lowered:
        return "grado"
    return None


def remove_accents(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    return "".join(char for char in normalized if not unicodedata.combining(char))


def absolute_url(base_url: str, href: str | None) -> str | None:
    # Descarta enlaces no navegables o de contacto y resuelve relativos contra la pagina.
    if not href:
        return None
    href = href.strip()
    if not href or href.startswith("#") or href.lower().startswith(("mailto:", "tel:")):
        return None
    return urljoin(base_url, href)


def is_probable_pdf_url(url: str | None) -> bool:
    # Algunas descargas no terminan en .pdf, por eso se aceptan rutas con
    # marcadores habituales como "pdf" o "descargar".
    if not url:
        return False
    path = urlparse(url).path.lower()
    return path.endswith(".pdf") or "pdf" in path or "descargar" in url.lower()


def content_hash(*parts: str | None) -> str:
    # Hash estable con separador nulo para evitar colisiones por concatenacion.
    digest = hashlib.sha256()
    for part in parts:
        digest.update((part or "").encode("utf-8", errors="ignore"))
        digest.update(b"\0")
    return digest.hexdigest()


def deduplicate_by_key(items: Iterable[T], key_func: Callable[[T], object]) -> list[T]:
    # Deduplicacion estable: conserva la primera aparicion y mantiene orden.
    seen = set()
    output: list[T] = []
    for item in items:
        key = key_func(item)
        if key in seen:
            continue
        seen.add(key)
        output.append(item)
    return output


def sleep_for_retry(attempt: int, base_delay: float) -> None:
    delay = base_delay * (2 ** max(attempt - 1, 0))
    LOGGER.debug("Retry delay %.2fs", delay)
    time.sleep(delay)


def dependency_error(package: str, install_hint: str) -> RuntimeError:
    return RuntimeError(
        f"Falta la dependencia `{package}`. Instala dependencias con "
        f"`pip install -r requirements.txt` o instala `{install_hint}`."
    )
