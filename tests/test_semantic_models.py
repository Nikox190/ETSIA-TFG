from __future__ import annotations

# Pruebas de conversion entre guia docente y documento semantico generico.

import unittest

from scrapper.semantic.models import GuiaDocenteDocumento, guia_to_semantic_document


class SemanticModelsTests(unittest.TestCase):
    def test_guia_to_semantic_document_preserves_legacy_contract(self) -> None:
        guia = GuiaDocenteDocumento(
            titulacion_nombre="Grado en Ingenieria Mecanica",
            tipo_titulacion="grado",
            curso_academico="2025-2026",
            curso_bloque="Primer curso",
            codigo_asignatura="606410101",
            nombre_asignatura="Matematicas I",
            creditos="6",
            cuatrimestre="1",
            caracter="Basico",
            fuente_tipo="pdf",
            source_url="https://example.test/guia.pdf",
            titulo_documento="Guia docente - 606410101 - Matematicas I",
            texto_completo_limpio="Texto limpio",
            secciones={"Evaluacion": "Sistema de evaluacion"},
            metadata_json={"html_url": "https://example.test/guia.html"},
        )

        semantic = guia_to_semantic_document(guia)

        self.assertEqual(guia.stable_key(), ("2025-2026", "Grado en Ingenieria Mecanica", "606410101"))
        self.assertEqual(guia.to_dict()["codigo_asignatura"], "606410101")
        self.assertEqual(semantic.document_type, "guia_docente")
        self.assertEqual(semantic.title, guia.titulo_documento)
        self.assertEqual(semantic.metadata_json["academic"]["codigo_asignatura"], "606410101")
        self.assertEqual(semantic.source_page_url, "https://example.test/guia.html")


if __name__ == "__main__":
    unittest.main()
