from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from rag_app.real_eval import load_questions, normalize_section_name, parse_section_header


class RealEvalSectionTests(unittest.TestCase):
    def test_load_questions_filters_by_full_section_header(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "questions.txt"
            path.write_text(
                "\n".join(
                    [
                        "# Generales",
                        "que eres tu",
                        "# Examenes y convocatorias",
                        "cuando es el examen de bases de datos",
                        "que examenes de junio hay",
                        "# Horarios y aulas",
                        "que horario tiene matematicas i",
                    ]
                ),
                encoding="utf-8",
            )

            questions = load_questions(
                path,
                [],
                None,
                sections=["Examenes y convocatorias"],
                offset=0,
            )

        self.assertEqual(
            questions,
            ["cuando es el examen de bases de datos", "que examenes de junio hay"],
        )

    def test_load_questions_filters_by_partial_section_name(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "questions.txt"
            path.write_text(
                "\n".join(
                    [
                        "# Examenes y convocatorias",
                        "cuando es el examen de bases de datos",
                        "# Calendario academico",
                        "que fecha de cierre de actas hay",
                    ]
                ),
                encoding="utf-8",
            )

            questions = load_questions(path, [], None, sections=["examenes"], offset=0)

        self.assertEqual(questions, ["cuando es el examen de bases de datos"])

    def test_section_normalization_accepts_hashes_accents_and_case(self) -> None:
        self.assertEqual(parse_section_header("# Examenes y convocatorias"), "Examenes y convocatorias")
        self.assertEqual(normalize_section_name("# Exámenes y Convocatorias"), "examenes y convocatorias")


if __name__ == "__main__":
    unittest.main()
