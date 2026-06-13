from __future__ import annotations

# Pruebas de construccion de metadatos y filtros para el indice ChromaDB.

import unittest

from rag_app.chroma_index import chroma_metadata, merge_where_filters


class ChromaIndexTests(unittest.TestCase):
    def test_chroma_metadata_includes_document_type_and_document_fields(self) -> None:
        metadata = chroma_metadata(
            {
                "chunk_id": "1",
                "document_id": "doc1",
                "document_type": "normativa",
                "title": "Reglamento",
                "source_page_url": "https://example.test/normativa",
                "fuente_tipo": "pdf",
                "source_url": "https://example.test/reglamento.pdf",
                "seccion": "Contenido",
                "chunk_index": 0,
                "chunk_count_documento": 1,
                "texto": "Texto",
                "metadata_json": {"category": "Normativa general"},
            }
        )

        self.assertEqual(metadata["document_type"], "normativa")
        self.assertEqual(metadata["title"], "Reglamento")
        self.assertEqual(metadata["category"], "Normativa general")

    def test_merge_where_filters_supports_document_type(self) -> None:
        where = merge_where_filters(None, course="2025-2026", codigo=None, titulacion=None, document_type="plazo_interes")

        self.assertEqual(where, {"$and": [{"document_type": "plazo_interes"}, {"curso_academico": "2025-2026"}]})


if __name__ == "__main__":
    unittest.main()
