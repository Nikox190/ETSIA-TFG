from __future__ import annotations

# Pruebas de deteccion simple de secciones en texto extraido de PDF.

import unittest
from unittest.mock import patch

from scrapper.semantic.pdf_utils import parse_pdf_semantic_document, split_pdf_sections


class PdfUtilsTests(unittest.TestCase):
    def test_parse_pdf_semantic_document_uses_mocked_extraction(self) -> None:
        with patch(
            "scrapper.semantic.pdf_utils.extract_pdf_text",
            return_value="Reglamento\nArticulo 1\nContenido suficiente del reglamento.",
        ):
            document = parse_pdf_semantic_document(
                b"%PDF",
                title="Reglamento",
                source_url="https://example.test/reglamento.pdf",
                source_page_url="https://example.test/normativa",
                document_type="normativa",
                metadata_json={"category": "Normativa general"},
            )

        self.assertEqual(document.document_type, "normativa")
        self.assertEqual(document.fuente_tipo, "pdf")
        self.assertEqual(document.metadata_json["category"], "Normativa general")
        self.assertIn("Articulo 1", document.sections)

    def test_split_pdf_sections_generic_headings(self) -> None:
        sections = split_pdf_sections("Contenido inicial\nPLAZOS\nSolicitud abierta\nANEXO\nTexto final")

        self.assertIn("PLAZOS", sections)
        self.assertIn("ANEXO", sections)


if __name__ == "__main__":
    unittest.main()
