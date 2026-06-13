from __future__ import annotations

# Pruebas de parsers HTML/listados de guias docentes.

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from scrapper.semantic.exporter import load_error_keys
from scrapper.semantic.models import GuiaDocenteMeta
from scrapper.semantic.scraper_guias_pdf import split_pdf_sections
from scrapper.semantic.scraper_index import (
    TitulacionListado,
    build_listado_url_for_course,
    parse_curso_academico,
    parse_titulaciones_index,
    supplement_titulaciones_for_course,
)


FIXTURES = Path(__file__).parent / "fixtures"


def read_fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


@unittest.skipIf(importlib.util.find_spec("bs4") is None, "beautifulsoup4 no instalado")
class HtmlParserTests(unittest.TestCase):
    def test_index_detecta_titulaciones_y_curso(self) -> None:
        html = read_fixture("index_sample.html")
        base_url = "https://www.uhu.es/etsi/guias-docentes-2023-2024/?cursoActual=1"

        curso = parse_curso_academico(base_url, html)
        titulaciones = parse_titulaciones_index(base_url, html)

        self.assertEqual(curso, "2023-2024")
        self.assertEqual(len(titulaciones), 2)
        self.assertEqual(titulaciones[0].tipo_titulacion, "grado")
        self.assertIn("grado=G25", titulaciones[0].listado_url)

    def test_supplement_titulaciones_rebuilds_target_course_urls(self) -> None:
        base_url = "https://www.uhu.es/etsi/guias-docentes/guias-docentes-2023-2024/?cursoActual=1"
        discovered = [
            TitulacionListado(
                nombre="Grado en Ingeniería Mecánica",
                tipo_titulacion="grado",
                listado_url="https://www.uhu.es/etsi/guias-docentes/guias-docentes-2023-2024/listado-guias/?grado=G25&curso=2023&cursoActual=1",
                grado_codigo="G25",
            )
        ]
        candidates = [
            discovered[0],
            TitulacionListado(
                nombre="Grado en Ingeniería Informática (2010)",
                tipo_titulacion="grado",
                listado_url="https://www.uhu.es/etsi/guias-docentes/guias-docentes-2025-2026/listado-guias/?grado=G26&curso=2025&cursoActual=1",
                grado_codigo="G26",
            ),
        ]

        supplemented = supplement_titulaciones_for_course(base_url, "2023-2024", discovered, candidates)

        self.assertEqual(len(supplemented), 2)
        self.assertEqual(supplemented[1].grado_codigo, "G26")
        self.assertIn("grado=G26", supplemented[1].listado_url)
        self.assertIn("curso=2023", supplemented[1].listado_url)

    def test_build_listado_url_for_course_uses_course_start_year(self) -> None:
        url = build_listado_url_for_course(
            "https://www.uhu.es/etsi/guias-docentes/guias-docentes-2024-2025/?cursoActual=1",
            "2024-2025",
            "G26",
        )

        self.assertTrue(url.endswith("listado-guias/?grado=G26&curso=2024&cursoActual=1"))

    def test_listado_extrae_meta_y_urls_absolutas(self) -> None:
        from scrapper.semantic.scraper_listados import parse_listado_guias

        html = read_fixture("listado_sample.html")
        metas = parse_listado_guias(
            "https://www.uhu.es/etsi/guias/listado-guias/?grado=G25",
            html,
            titulacion=None,
            curso_academico="2023-2024",
        )

        self.assertEqual(len(metas), 1)
        self.assertEqual(metas[0].codigo_asignatura, "606410101")
        self.assertEqual(metas[0].nombre_asignatura, "Matemáticas I")
        self.assertEqual(metas[0].curso_bloque, "Primer curso")
        self.assertTrue(metas[0].html_url.endswith("guia_2324/?codigo=606410101"))
        self.assertTrue(metas[0].pdf_url.endswith("guia_pdf/?codigo=606410101"))

    def test_guia_html_extrae_texto_y_secciones_sin_ruido(self) -> None:
        from scrapper.semantic.scraper_guias_html import parse_guia_html

        meta = GuiaDocenteMeta(
            titulacion_nombre="Grado en Ingeniería Mecánica",
            tipo_titulacion="grado",
            curso_academico="2023-2024",
            curso_bloque="Primer curso",
            codigo_asignatura="606410101",
            nombre_asignatura="Matemáticas I",
            creditos="6",
            cuatrimestre="1",
            caracter="Básico",
            html_url="https://example.test/guia",
            pdf_url="https://example.test/guia.pdf",
        )

        doc = parse_guia_html(read_fixture("guia_sample.html"), meta, "https://example.test/guia")

        self.assertEqual(doc.fuente_tipo, "html")
        self.assertIn("Comprender los fundamentos", doc.texto_completo_limpio)
        self.assertNotIn("Menu principal", doc.texto_completo_limpio)
        self.assertIn("Objetivos", doc.secciones)


class PdfParserTests(unittest.TestCase):
    def test_split_pdf_sections_detecta_bloques_basicos(self) -> None:
        text = """
        DATOS BÁSICOS
        Código 606410101
        OBJETIVOS
        Comprender los fundamentos.
        SISTEMA DE EVALUACIÓN
        Prueba escrita final.
        """

        sections = split_pdf_sections(text)

        self.assertIn("DATOS BÁSICOS", sections)
        self.assertIn("OBJETIVOS", sections)
        self.assertIn("Comprender", sections["OBJETIVOS"])


class ExporterTests(unittest.TestCase):
    def test_load_error_keys_uses_stable_guide_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "errors.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "curso_academico": "2024-2025",
                        "titulacion_nombre": "Grado A",
                        "codigo_asignatura": "123",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            keys = load_error_keys(path)

        self.assertEqual(keys, {("2024-2025", "Grado A", "123")})


if __name__ == "__main__":
    unittest.main()
