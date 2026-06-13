from __future__ import annotations

# Pruebas del scraper de normativa/plazos y descubrimiento de enlaces.

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scrapper.semantic.scraper_documents import (
    discover_document_links,
    scrape_document_page_to_jsonl,
)


class _FakeClient:
    def __init__(self, pages: dict[str, str]) -> None:
        self.pages = pages

    def get_text(self, url: str) -> str:
        return self.pages[url]

    def get_bytes(self, url: str) -> bytes:
        return f"PDF {url}".encode()


class ScraperDocumentsTests(unittest.TestCase):
    def test_normativa_discovers_categories_direct_pdf_and_subpage_pdf(self) -> None:
        pages = {
            "https://example.test/normativa/": """
                <main><h1>Normativa</h1>
                <p>Normativa General</p>
                <ul>
                  <li><a href="/regimen.pdf">Reglamento de Régimen Interno</a></li>
                  <li><a href="/evaluacion/">Evaluación</a></li>
                </ul>
                <h4>Lo último en la ETSI</h4><a href="/news">Noticia</a></main>
            """,
            "https://example.test/evaluacion/": """
                <main><h1>Evaluación</h1><a href="/evaluacion.pdf">Normativa de evaluación</a></main>
            """,
        }
        links = discover_document_links("https://example.test/normativa/", _FakeClient(pages), "normativa")

        self.assertEqual([link.title for link in links], ["Reglamento de Régimen Interno", "Normativa de evaluación"])
        self.assertTrue(all("Noticia" not in link.title for link in links))
        self.assertEqual(links[0].category, "Normativa General")

    def test_plazos_extracts_all_courses_and_writes_documents(self) -> None:
        pages = {
            "https://example.test/plazos/": """
                <main><h1>Plazos de Interés</h1>
                <ul><li><a href="/2026.pdf">Curso 2026-2027</a></li>
                    <li><a href="/2025.pdf">Curso 2025-2026</a></li></ul>
                </main>
            """,
        }
        with tempfile.TemporaryDirectory() as tmp, patch(
            "scrapper.semantic.pdf_utils.extract_pdf_text",
            return_value="PLAZOS\nSolicitud y matricula con contenido suficiente para chunking.",
        ):
            result = scrape_document_page_to_jsonl(
                page_url="https://example.test/plazos/",
                output=Path(tmp) / "plazos.jsonl",
                errors_output=Path(tmp) / "errors.jsonl",
                client=_FakeClient(pages),
                source_type="plazo_interes",
            )

        self.assertEqual(result["documents_total"], 2)
        self.assertEqual(result["errors_total"], 0)


if __name__ == "__main__":
    unittest.main()
