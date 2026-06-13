from __future__ import annotations

# Pruebas del pipeline semantico multi-curso y manifiestos.

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scrapper.semantic.pipeline import parse_course_range, read_manifest, run_pipeline, write_manifest


class SemanticPipelineTests(unittest.TestCase):
    def test_parse_course_range_still_supports_ranges(self) -> None:
        self.assertEqual(parse_course_range("2024-2025:2025-2026"), ["2024-2025", "2025-2026"])

    def test_write_manifest_uses_mixed_format(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = write_manifest(
                Path(tmp),
                [{"course": "2025-2026", "output": "guides.jsonl"}],
                regulations={"source_page_url": "u1", "documents_total": 1, "errors_total": 0, "output": "n.jsonl"},
                deadlines={"source_page_url": "u2", "documents_total": 2, "errors_total": 0, "output": "p.jsonl"},
            )
            manifest = read_manifest(path)

        self.assertEqual(manifest["kind"], "semantic_corpus")
        self.assertEqual(manifest["sources"]["guides"][0]["course"], "2025-2026")
        self.assertEqual(manifest["sources"]["regulations"]["documents_total"], 1)

    def test_read_manifest_accepts_legacy_courses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            path.write_text('{"courses":[{"course":"2025-2026","output":"g.jsonl"}]}', encoding="utf-8")
            manifest = read_manifest(path)

        self.assertEqual(manifest["sources"]["guides"][0]["course"], "2025-2026")

    def test_sources_guides_does_not_scrape_documents(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch(
            "scrapper.semantic.pipeline.scrape_course_to_files",
            return_value={
                "curso_academico": "2025-2026",
                "documents_total": 1,
                "errors_total": 0,
                "catalog_count": 1,
                "output": str(Path(tmp) / "g.jsonl"),
                "debug_csv": "",
                "meta_csv": "",
                "errors_output": "",
            },
        ), patch("scrapper.semantic.pipeline.scrape_normativa_to_files") as normativa, patch(
            "scrapper.semantic.pipeline.scrape_plazos_to_files"
        ) as plazos:
            manifest = run_pipeline(
                courses=["2025-2026"],
                output_root=Path(tmp),
                sources=["guides"],
                timeout=1,
                retries=0,
                html_timeout=1,
                html_retries=0,
                verify_ssl=True,
                no_resume=True,
            )

        self.assertEqual(manifest["sources"]["guides"][0]["course"], "2025-2026")
        normativa.assert_not_called()
        plazos.assert_not_called()

    def test_pipeline_passes_reference_titulaciones_to_course_scraper(self) -> None:
        captured = []

        def fake_scrape_course_to_files(**kwargs):
            captured.append(kwargs)
            course = kwargs["base_url"].split("guias-docentes-", 1)[1].split("/", 1)[0]
            return {
                "curso_academico": course,
                "documents_total": 1,
                "errors_total": 0,
                "catalog_count": 1,
                "output": str(Path(kwargs["output"])),
                "debug_csv": str(Path(kwargs["debug_csv"])),
                "meta_csv": str(Path(kwargs["meta_csv"])),
                "errors_output": str(Path(kwargs["errors_output"])),
            }

        index_2023 = '<a href="listado-guias/?grado=G25&amp;curso=2023&amp;cursoActual=1">Grado en Ingeniería Mecánica</a>'
        index_2025 = """
        <a href="listado-guias/?grado=G25&amp;curso=2025&amp;cursoActual=1">Grado en Ingeniería Mecánica</a>
        <a href="listado-guias/?grado=G26&amp;curso=2025&amp;cursoActual=1">Grado en Ingeniería Informática (2010)</a>
        """

        class FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            def get_text(self, url):
                if "2025-2026" in url:
                    return index_2025
                return index_2023

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as tmp, patch(
            "scrapper.semantic.pipeline.HttpClient",
            FakeClient,
        ), patch(
            "scrapper.semantic.pipeline.scrape_course_to_files",
            fake_scrape_course_to_files,
        ):
            run_pipeline(
                courses=["2023-2024", "2025-2026"],
                output_root=Path(tmp),
                sources=["guides"],
                timeout=1,
                retries=0,
                html_timeout=1,
                html_retries=0,
                verify_ssl=True,
                no_resume=True,
            )

        supplemental = captured[0]["supplemental_titulaciones"]
        self.assertEqual({item.grado_codigo for item in supplemental}, {"G25", "G26"})

    def test_guides_only_preserves_existing_document_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch(
            "scrapper.semantic.pipeline.discover_reference_titulaciones",
            return_value=[],
        ), patch(
            "scrapper.semantic.pipeline.scrape_course_to_files",
            return_value={
                "curso_academico": "2025-2026",
                "documents_total": 1,
                "errors_total": 0,
                "catalog_count": 1,
                "output": str(Path(tmp) / "g.jsonl"),
                "debug_csv": "",
                "meta_csv": "",
                "errors_output": "",
            },
        ):
            write_manifest(
                Path(tmp),
                [{"course": "2024-2025", "output": "old.jsonl"}],
                regulations={"source_page_url": "reg", "documents_total": 3, "errors_total": 0, "output": "reg.jsonl"},
                deadlines={"source_page_url": "dead", "documents_total": 4, "errors_total": 0, "output": "dead.jsonl"},
            )
            manifest = run_pipeline(
                courses=["2025-2026"],
                output_root=Path(tmp),
                sources=["guides"],
                timeout=1,
                retries=0,
                html_timeout=1,
                html_retries=0,
                verify_ssl=True,
                no_resume=True,
            )

        self.assertEqual(manifest["sources"]["regulations"]["documents_total"], 3)
        self.assertEqual(manifest["sources"]["deadlines"]["documents_total"], 4)
        self.assertEqual({item["course"] for item in manifest["sources"]["guides"]}, {"2024-2025", "2025-2026"})


if __name__ == "__main__":
    unittest.main()
