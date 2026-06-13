from __future__ import annotations

# Pruebas de resolucion de la raiz del proyecto.

import unittest
from pathlib import Path

from database.config import DATABASE_URL, PROJECT_ROOT as DATABASE_PROJECT_ROOT
from project_paths import PROJECT_ROOT as SHARED_PROJECT_ROOT
from rag_app.config import PROJECT_ROOT as RAG_PROJECT_ROOT


class ProjectPathContractsTests(unittest.TestCase):
    def test_shared_project_root_points_to_repository_root(self) -> None:
        self.assertEqual(SHARED_PROJECT_ROOT, Path(__file__).resolve().parent.parent)

    def test_database_and_rag_share_project_root(self) -> None:
        self.assertEqual(DATABASE_PROJECT_ROOT, SHARED_PROJECT_ROOT)
        self.assertEqual(RAG_PROJECT_ROOT, SHARED_PROJECT_ROOT)

    def test_database_url_is_mysql_contract_placeholder(self) -> None:
        self.assertEqual(DATABASE_URL, "mysql+pymysql://<configured-via-env>")


if __name__ == "__main__":
    unittest.main()
