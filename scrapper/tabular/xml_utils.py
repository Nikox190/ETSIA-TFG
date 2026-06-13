# Utilidades compartidas para descargar XML tabular y convertir enteros seguros.
# Se usa en los parsers de calendario, examenes y horarios para mantener una
# misma politica de User-Agent, SSL opcional y limpieza previa del XML.

import ssl
from urllib.request import Request, urlopen


DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)


def to_int(value: str | None) -> int | None:
    # Conversion tolerante: los XML pueden traer atributos vacios o no numericos.
    if value is None or value == "":
        return None
    try:
        return int(value)
    except ValueError:
        return None


def fetch_xml_url(url: str, insecure: bool, timeout: int) -> str:
    # Descarga endpoints XML antiguos de la ETSI/UHU con cabecera de navegador.
    request = Request(url=url, headers={"User-Agent": DEFAULT_USER_AGENT})
    context = ssl._create_unverified_context() if insecure else None
    with urlopen(request, timeout=timeout, context=context) as response:
        content = response.read().decode("utf-8", errors="replace")

    # Algunas respuestas antiguas anteponen warnings HTML al documento XML.
    xml_start = content.find("<?xml")
    if xml_start > 0:
        content = content[xml_start:]
    return content
