from __future__ import annotations

# Pruebas de la rama semantica incremental del controlador de actualizaciones.

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from automation.update_controller.config import config_from_dict
from automation.update_controller import semantic


class UpdateControllerSemanticTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.config = config_from_dict(
            {
                "pipelines": {"tabular": False, "semantic": True},
                "paths": {
                    "semantic_root": "../semantic",
                    "semantic_tmp_root": "../semantic_tmp",
                    "vector_db_root": "../vector_db/chroma",
                    "backup_root": "../backups",
                },
                "semantic": {"courses": ["2025-2026"]},
            },
            config_path=self.root / "config" / "update.toml",
        )
        self.course = "2025-2026"
        self.current_doc = self._doc(content_hash="same", text="contenido actual suficiente")
        self._write_course(self.config.paths.semantic_root, self.course, [self.current_doc], errors=[])
        (self.config.paths.vector_db_root / "collection").mkdir(parents=True)
        (self.config.paths.vector_db_root / "collection" / "sentinel.txt").write_text("keep", encoding="utf-8")

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def _doc(self, *, content_hash: str, text: str, code: str = "606410101") -> dict:
        return {
            "curso_academico": self.course,
            "titulacion_nombre": "Grado en Ingenieria Mecanica",
            "codigo_asignatura": code,
            "nombre_asignatura": "Matematicas I",
            "source_url": f"https://example.test/{code}",
            "secciones": {"Contenido": text},
            "metadata_json": {"content_hash": content_hash},
        }

    def _write_course(self, root: Path, course: str, documents: list[dict], errors: list[dict]) -> None:
        paths = semantic.semantic_course_paths(root, course)
        paths["root"].mkdir(parents=True, exist_ok=True)
        semantic.write_jsonl(paths["output"], documents)
        semantic.write_jsonl(paths["errors_output"], errors)
        paths["debug_csv"].write_text("codigo,status\n", encoding="utf-8")
        paths["meta_csv"].write_text("codigo,nombre\n" + "\n".join(doc["codigo_asignatura"] for doc in documents), encoding="utf-8")

    def _mock_pipeline(self, documents: list[dict], errors: list[dict] | None = None, catalog_count: int | None = None):
        errors = errors or []

        def fake_pipeline(_config, course: str, output_root: Path) -> dict:
            self._write_course(output_root, course, documents, errors)
            return {
                "course": course,
                "documents_total": len(documents),
                "errors_total": len(errors),
                "catalog_count": len(documents) + len(errors) if catalog_count is None else catalog_count,
            }

        return fake_pipeline

    def test_process_course_no_changes(self) -> None:
        with patch("automation.update_controller.semantic.run_semantic_pipeline", side_effect=self._mock_pipeline([self.current_doc])):
            result = semantic.process_course(self.config, self.course, run_id="run_no_changes", dry_run=False)

        self.assertEqual(result["status"], "ok")
        self.assertFalse(result["updated"])
        self.assertEqual(result["reason"], "no_changes")
        self.assertFalse((self.config.paths.semantic_tmp_root / "run_no_changes").exists())

    def test_diff_detects_new_and_changed_guides(self) -> None:
        changed_doc = self._doc(content_hash="changed", text="contenido modificado")
        new_doc = self._doc(content_hash="new", text="contenido nuevo", code="606410102")
        diff = semantic.diff_semantic_guides([self.current_doc], [changed_doc, new_doc], failed_keys=set())

        self.assertTrue(diff["changed"])
        self.assertEqual(diff["new"], 1)
        self.assertEqual(diff["changed_guides"], 1)
        self.assertEqual(diff["removed"], 0)
        self.assertEqual(len(diff["merged_documents"]), 2)

    def test_incomplete_scrape_preserves_current_corpus(self) -> None:
        with patch(
            "automation.update_controller.semantic.run_semantic_pipeline",
            side_effect=self._mock_pipeline([], catalog_count=1),
        ):
            result = semantic.process_course(self.config, self.course, run_id="run_incomplete", dry_run=False)

        current_paths = semantic.semantic_course_paths(self.config.paths.semantic_root, self.course)
        self.assertEqual(result["reason"], "semantic_scrape_incomplete")
        self.assertEqual(semantic.read_jsonl(current_paths["output"]), [self.current_doc])

    def test_unpublished_future_course_is_reported_without_failing_branch(self) -> None:
        with patch(
            "automation.update_controller.semantic.run_semantic_pipeline",
            side_effect=RuntimeError("404 Client Error: Not Found for url: https://example.test/2026-2027"),
        ):
            result = semantic.process_course(self.config, self.course, run_id="run_unavailable", dry_run=False)

        self.assertEqual(result["status"], "ok")
        self.assertFalse(result["updated"])
        self.assertEqual(result["reason"], "semantic_source_unavailable")
        self.assertFalse((self.config.paths.semantic_tmp_root / "run_unavailable").exists())

    def test_dry_run_does_not_modify_final_corpus_or_chroma(self) -> None:
        changed_doc = self._doc(content_hash="changed", text="contenido cambiado")
        with patch("automation.update_controller.semantic.run_semantic_pipeline", side_effect=self._mock_pipeline([changed_doc])):
            result = semantic.process_course(self.config, self.course, run_id="run_dry", dry_run=True)

        current_paths = semantic.semantic_course_paths(self.config.paths.semantic_root, self.course)
        self.assertEqual(result["reason"], "dry_run_would_update")
        self.assertEqual(semantic.read_jsonl(current_paths["output"]), [self.current_doc])
        self.assertTrue((self.config.paths.vector_db_root / "collection" / "sentinel.txt").exists())

    def test_apply_failure_restores_backup(self) -> None:
        changed_doc = self._doc(content_hash="changed", text="contenido cambiado")
        current_paths = semantic.semantic_course_paths(self.config.paths.semantic_root, self.course)

        def failing_apply(_config, _course, _current_paths, _scraped_paths, _diff) -> None:
            semantic.write_jsonl(current_paths["output"], [changed_doc])
            raise RuntimeError("apply failed")

        with (
            patch("automation.update_controller.semantic.run_semantic_pipeline", side_effect=self._mock_pipeline([changed_doc])),
            patch("automation.update_controller.semantic.apply_semantic_course_update", side_effect=failing_apply),
        ):
            with self.assertRaises(RuntimeError):
                semantic.process_course(self.config, self.course, run_id="run_restore", dry_run=False)

        self.assertEqual(semantic.read_jsonl(current_paths["output"]), [self.current_doc])
        self.assertTrue((self.config.paths.vector_db_root / "collection" / "sentinel.txt").exists())

    def test_apply_failure_reports_restore_failure_without_hiding_original(self) -> None:
        changed_doc = self._doc(content_hash="changed", text="contenido cambiado")

        def failing_apply(_config, _course, _current_paths, _scraped_paths, _diff) -> None:
            raise RuntimeError("apply failed")

        def failing_restore(_config, _backup_path) -> None:
            raise PermissionError("locked chroma")

        with (
            patch("automation.update_controller.semantic.run_semantic_pipeline", side_effect=self._mock_pipeline([changed_doc])),
            patch("automation.update_controller.semantic.apply_semantic_course_update", side_effect=failing_apply),
            patch("automation.update_controller.semantic.restore_semantic_assets", side_effect=failing_restore),
        ):
            with self.assertRaisesRegex(RuntimeError, "semantic_apply_failed: RuntimeError: apply failed; semantic_restore_failed: PermissionError: locked chroma"):
                semantic.process_course(self.config, self.course, run_id="run_restore_failure", dry_run=False)

    def test_update_chroma_closes_client_when_embedding_fails(self) -> None:
        chunks_root = self.config.paths.semantic_root / "chunks"
        chunks_root.mkdir(parents=True, exist_ok=True)
        semantic.write_jsonl(
            chunks_root / "semantic_chunks.jsonl",
            [
                {
                    "chunk_id": "chunk-1",
                    "document_id": "doc-1",
                    "texto": "texto suficientemente largo",
                    "document_type": "guia_docente",
                }
            ],
        )

        class FakeCollection:
            metadata = {}

            def delete(self, *, where):
                return None

        class FakeClient:
            def __init__(self) -> None:
                self.closed = False

            def get_or_create_collection(self, *, name, metadata):
                return FakeCollection()

            def close(self) -> None:
                self.closed = True

        class FakeChroma:
            def __init__(self, client: FakeClient) -> None:
                self.client = client

            def PersistentClient(self, *, path):
                return self.client

        class FailingEmbeddingBackend:
            def embed_documents(self, texts):
                raise RuntimeError("embedding failed")

        fake_client = FakeClient()
        with (
            patch("rag_app.chroma_index.load_chromadb", return_value=FakeChroma(fake_client)),
            patch("rag_app.embeddings.create_embedding_backend", return_value=FailingEmbeddingBackend()),
        ):
            with self.assertRaisesRegex(RuntimeError, "embedding failed"):
                semantic.update_chroma(self.config.paths.vector_db_root, self.config.paths.semantic_root, ["doc-1"])

        self.assertTrue(fake_client.closed)


if __name__ == "__main__":
    unittest.main()
