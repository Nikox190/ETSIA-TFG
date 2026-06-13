from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rag_app.guide_professors import GuideContext, audit_professor_blocks, find_professors_for_context


class GuideProfessorExtractionTests(unittest.TestCase):
    def test_extracts_structured_professors_from_dynamic_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            guide_path = root / "guides-2025.jsonl"
            manifest_path = root / "manifest.json"
            _write_manifest(manifest_path, "2025-2026", guide_path)
            _write_guides(
                guide_path,
                [
                    {
                        "curso_academico": "2025-2026",
                        "codigo_asignatura": "606010103",
                        "nombre_asignatura": "Tecnologia de Computadores",
                        "titulacion_nombre": "Grado en Ingenieria Informatica (2010)",
                        "source_url": "https://example.test/606010103",
                        "secciones": {
                            "ARQUITECTURA Y TECNOLOGIA DE COMPUTADORES": (
                                "Curso: Cuatrimestre\n"
                                "DATOS DEL PROFESORADO (*Profesorado coordinador de la asignatura)\n"
                                "Nombre: E-mail: Teléfono:\n"
                                "* Ana Maria Perez Lopez ana.perez@uhu.es 959 217 111\n"
                                "Luis Gomez Ruiz luis.gomez@uhu.es 959 217 222\n"
                                "Datos adicionales del profesorado (Tutorías, Horarios, Despachos, etc... )\n"
                                "Tutorias publicadas en Moodle."
                            )
                        },
                    }
                ],
            )

            results = find_professors_for_context(
                GuideContext(
                    subject="Tecnologia de Computadores",
                    degree="Grado en Ingenieria Informatica (2010)",
                    code="606010103",
                    academic_courses=("2025-2026",),
                ),
                manifest_path=manifest_path,
            )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].quality, "exact")
        self.assertEqual([item.name for item in results[0].professors], ["Ana Maria Perez Lopez", "Luis Gomez Ruiz"])
        self.assertTrue(results[0].professors[0].coordinator)
        self.assertEqual(results[0].professors[0].email, "ana.perez@uhu.es")

    def test_same_tool_accepts_multiple_courses_without_mixing_years(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path_2024 = root / "guides-2024.jsonl"
            path_2025 = root / "guides-2025.jsonl"
            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "sources": {
                            "guides": [
                                {"curso_academico": "2024-2025", "output": str(path_2024)},
                                {"curso_academico": "2025-2026", "output": str(path_2025)},
                            ]
                        }
                    }
                ),
                encoding="utf-8",
            )
            _write_guides(path_2024, [_guide_doc("2024-2025", "606410102", "Fisica I", "Grado en Ingenieria Mecanica", "Profesor Antiguo viejo@uhu.es")])
            _write_guides(path_2025, [_guide_doc("2025-2026", "606410102", "Fisica I", "Grado en Ingenieria Mecanica", "Profesor Nuevo nuevo@uhu.es")])

            results = find_professors_for_context(
                GuideContext(
                    subject="Fisica I",
                    degree="Grado en Ingenieria Mecanica",
                    code="606410102",
                    academic_courses=("2024-2025", "2025-2026"),
                ),
                manifest_path=manifest_path,
            )

        by_course = {item.course: item.professors[0].name for item in results}
        self.assertEqual(by_course["2024-2025"], "Profesor Antiguo")
        self.assertEqual(by_course["2025-2026"], "Profesor Nuevo")

    def test_audit_counts_structured_raw_and_missing_blocks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            guide_path = root / "guides.jsonl"
            manifest_path = root / "manifest.json"
            _write_manifest(manifest_path, "2025-2026", guide_path)
            _write_guides(
                guide_path,
                [
                    _guide_doc("2025-2026", "1", "A", "Grado A", "Profesora Uno uno@uhu.es"),
                    {"curso_academico": "2025-2026", "codigo_asignatura": "2", "nombre_asignatura": "B", "titulacion_nombre": "Grado A", "secciones": {"X": "DATOS DEL PROFESORADO\nPendiente de concretar"}},
                    {"curso_academico": "2025-2026", "codigo_asignatura": "3", "nombre_asignatura": "C", "titulacion_nombre": "Grado A", "secciones": {"X": "Sin datos"}},
                ],
            )

            summary = audit_professor_blocks(manifest_path)

        self.assertEqual(summary["total"], 3)
        self.assertEqual(summary["structured"], 1)
        self.assertEqual(summary["raw_only"], 1)
        self.assertEqual(summary["missing"], 1)

    def test_email_blocks_do_not_treat_contents_as_professor_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            guide_path = root / "guides.jsonl"
            manifest_path = root / "manifest.json"
            _write_manifest(manifest_path, "2023-2024", guide_path)
            _write_guides(
                guide_path,
                [
                    {
                        "curso_academico": "2023-2024",
                        "codigo_asignatura": "606410102",
                        "nombre_asignatura": "Fisica I",
                        "titulacion_nombre": "Grado en Ingenieria Mecanica",
                        "secciones": {
                            "Profesores que imparten la asignatura": (
                                "Profesores que imparten la asignatura\n"
                                "Nombre Correo Telefono Despacho Gomez Santamaria, Mario Emilio mario.gomez@dfa.uhu.es 959 219 782\n"
                                "Mecánica del punto material.\n"
                                "Trabajo y energía.\n"
                                "Oscilaciones y Ondas."
                            )
                        },
                    }
                ],
            )

            results = find_professors_for_context(
                GuideContext(
                    subject="Fisica I",
                    degree="Grado en Ingenieria Mecanica",
                    code="606410102",
                    academic_courses=("2023-2024",),
                ),
                manifest_path=manifest_path,
            )

        self.assertEqual(len(results[0].professors), 1)
        self.assertEqual(results[0].professors[0].name, "Gomez Santamaria, Mario Emilio")


def _write_manifest(path: Path, course: str, guide_path: Path) -> None:
    path.write_text(json.dumps({"sources": {"guides": [{"curso_academico": course, "output": str(guide_path)}]}}), encoding="utf-8")


def _write_guides(path: Path, docs: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(doc, ensure_ascii=False) for doc in docs), encoding="utf-8")


def _guide_doc(course: str, code: str, subject: str, degree: str, professor_line: str) -> dict:
    return {
        "curso_academico": course,
        "codigo_asignatura": code,
        "nombre_asignatura": subject,
        "titulacion_nombre": degree,
        "secciones": {
            "DATOS": (
                "DATOS DEL PROFESORADO (*Profesorado coordinador de la asignatura)\n"
                "Nombre: E-mail: Teléfono:\n"
                f"{professor_line}\n"
                "DATOS ESPECIFICOS DE LA ASIGNATURA"
            )
        },
    }


if __name__ == "__main__":
    unittest.main()
