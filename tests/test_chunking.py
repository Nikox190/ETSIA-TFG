from __future__ import annotations

# Pruebas de chunking semantico para guias, normativa y manifiestos.

import unittest

from rag_app.chunking import build_chunks_for_document, normalize_section_title


class ChunkingTests(unittest.TestCase):
    def test_chunk_preserves_core_metadata(self) -> None:
        document = {
            "curso_academico": "2025-2026",
            "titulacion_nombre": "Grado en Ingeniería Mecánica",
            "tipo_titulacion": "grado",
            "codigo_asignatura": "606410101",
            "nombre_asignatura": "Matemáticas I",
            "curso_bloque": "Primer curso",
            "creditos": "6",
            "cuatrimestre": "1",
            "caracter": "Básico",
            "fuente_tipo": "pdf",
            "source_url": "https://example.test/guia.pdf",
            "titulo_documento": "Guía docente de Matemáticas I",
            "metadata_json": {"parser": "pdf"},
            "secciones": {
                "8.1 Sistemas de evaluación": "La evaluación continua incluye pruebas y prácticas." * 20,
            },
        }

        chunks = build_chunks_for_document(document, max_chars=500, overlap_chars=50, min_chars=120)

        self.assertGreaterEqual(len(chunks), 1)
        self.assertEqual(chunks[0].curso_academico, "2025-2026")
        self.assertEqual(chunks[0].codigo_asignatura, "606410101")
        self.assertEqual(chunks[0].seccion, "8.1 Sistemas de evaluación")
        self.assertIn("evaluación continua", chunks[0].texto.lower())

    def test_long_fake_heading_becomes_contenido(self) -> None:
        title = "profesional y posean las competencias que suelen demostrarse por medio de la elaboración y"

        self.assertEqual(normalize_section_title(title), "Contenido")


    def test_long_content_like_heading_is_preserved_in_text(self) -> None:
        document = {
            "document_id": "norm-1",
            "document_type": "normativa",
            "title": "Normativa de evaluacion",
            "source_url": "https://example.test/evaluacion.pdf",
            "fuente_tipo": "pdf",
            "sections": {
                "Cuando los planes prevean un porcentaje mayor del 70% para evaluar una prueba, ninguna actividad de evaluacion continua podra superar ese porcentaje.": "La guia docente debera adaptarse a este limite.",
            },
        }

        chunks = build_chunks_for_document(document, max_chars=500, overlap_chars=0, min_chars=20)

        self.assertEqual(chunks[0].seccion, "Contenido")
        self.assertIn("70%", chunks[0].texto)
        self.assertIn("evaluacion continua", chunks[0].texto)

    def test_normativa_adds_full_text_fallback_when_sections_miss_content(self) -> None:
        document = {
            "document_id": "norm-1",
            "document_type": "normativa",
            "title": "Normativa de evaluacion",
            "source_url": "https://example.test/evaluacion.pdf",
            "fuente_tipo": "pdf",
            "sections": {"Articulo 8": "Esto implicara la renuncia expresa a la evaluacion continua." * 5},
            "text": (
                "Para acogerse a la evaluacion unica final, el estudiante, en las dos primeras semanas "
                "de imparticion de la asignatura, debera comunicarlo al profesorado. "
            )
            * 4,
        }

        chunks = build_chunks_for_document(document, max_chars=500, overlap_chars=0, min_chars=20)

        self.assertTrue(any("dos primeras semanas" in chunk.texto for chunk in chunks))

    def test_normativa_without_subject_generates_valid_chunks(self) -> None:
        document = {
            "document_id": "norm-1",
            "document_type": "normativa",
            "title": "Normativa de evaluacion",
            "source_url": "https://example.test/evaluacion.pdf",
            "source_page_url": "https://example.test/normativa",
            "fuente_tipo": "pdf",
            "sections": {"Evaluacion": "La normativa regula la evaluacion de las titulaciones. " * 10},
            "metadata_json": {"category": "Evaluacion"},
        }

        chunks = build_chunks_for_document(document, max_chars=500, overlap_chars=50, min_chars=120)

        self.assertGreaterEqual(len(chunks), 1)
        self.assertEqual(chunks[0].document_type, "normativa")
        self.assertEqual(chunks[0].codigo_asignatura, "")
        self.assertEqual(chunks[0].title, "Normativa de evaluacion")

    def test_plazo_generates_chunks_with_course_but_without_subject(self) -> None:
        document = {
            "document_id": "plazo-1",
            "document_type": "plazo_interes",
            "title": "Curso 2025-2026",
            "source_url": "https://example.test/plazos-2025.pdf",
            "source_page_url": "https://example.test/plazos",
            "fuente_tipo": "pdf",
            "sections": {"PLAZOS": "Plazos de matricula y solicitud para el curso academico. " * 10},
            "metadata_json": {"curso_academico": "2025-2026"},
        }

        chunks = build_chunks_for_document(document, max_chars=500, overlap_chars=50, min_chars=120)

        self.assertEqual(chunks[0].document_type, "plazo_interes")
        self.assertEqual(chunks[0].curso_academico, "2025-2026")
        self.assertEqual(chunks[0].codigo_asignatura, "")


if __name__ == "__main__":
    unittest.main()
