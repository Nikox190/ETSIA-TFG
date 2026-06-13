from __future__ import annotations

# Cliente HTTP con cabeceras y reintentos comunes para scraping de la web ETSI/UHU.
# Centraliza User-Agent, timeouts, retry policy y verificacion SSL para que los
# scrapers no dupliquen la configuracion de red.

import logging
from dataclasses import dataclass, field
from typing import Any

from scrapper.semantic.normalizer import dependency_error


LOGGER = logging.getLogger(__name__)


DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}


@dataclass(slots=True)
class HttpClient:
    timeout: int = 30
    retries: int = 3
    retry_delay: float = 1.0
    verify_ssl: bool = True
    session: Any = field(init=False)

    def __post_init__(self) -> None:
        # requests se importa aqui para dar un error claro si falta la dependencia.
        try:
            import requests
            from requests.adapters import HTTPAdapter
            from urllib3.util.retry import Retry
        except ModuleNotFoundError as exc:
            raise dependency_error("requests", "requests") from exc

        self.session = requests.Session()
        self.session.headers.update(DEFAULT_HEADERS)
        # Retry cubre errores transitorios tipicos de scraping web sin repetir
        # manualmente la llamada en cada parser.
        retry = Retry(
            total=self.retries,
            read=self.retries,
            connect=self.retries,
            status=self.retries,
            backoff_factor=self.retry_delay,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET", "HEAD"),
        )
        self.session.mount("http://", HTTPAdapter(max_retries=retry))
        self.session.mount("https://", HTTPAdapter(max_retries=retry))

    def get_text(self, url: str) -> str:
        # Fuerza una codificacion razonable para HTML institucional antiguo.
        LOGGER.debug("GET text %s", url)
        response = self.session.get(url, timeout=self.timeout, verify=self.verify_ssl)
        response.raise_for_status()
        response.encoding = response.encoding or response.apparent_encoding or "utf-8"
        return response.text

    def get_bytes(self, url: str) -> bytes:
        # Usado principalmente para PDFs, donde no se debe decodificar el cuerpo.
        LOGGER.debug("GET bytes %s", url)
        response = self.session.get(url, timeout=self.timeout, verify=self.verify_ssl)
        response.raise_for_status()
        return response.content

    def close(self) -> None:
        self.session.close()
