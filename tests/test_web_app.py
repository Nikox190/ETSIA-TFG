from __future__ import annotations

# Pruebas de endpoints FastAPI y serializacion de respuestas del chat.

import importlib.util
import unittest

from rag_app.conversation_store import ConversationStore
from rag_app.query_engine.models import CoverageReport, EngineResponse, Evidence, PlanStep, QueryPlan, StepExecution, ToolResult
from tabular.models import DegreeOption, ProfileOptions


FASTAPI_AVAILABLE = importlib.util.find_spec("fastapi") is not None


class _FakeEngineResponse:
    def __init__(self, question: str, *, degree: str | None, degree_year: str | None, academic_course: str | None) -> None:
        step = PlanStep(id="step_1", tool="search_guides", status="ok", summary="ok")
        result = ToolResult(
            tool="search_guides",
            status="ok",
            summary="ok",
            evidence=[Evidence(kind="semantic", title="Guia", text="Texto")],
            coverage="partial",
        )
        response = EngineResponse(
            question=question,
            answer="Respuesta de prueba",
            plan=QueryPlan(question=question, complexity="simple", steps=(step,)),
            steps=(StepExecution(step=step, result=result),),
            coverage=CoverageReport(status="partial", explanation="test"),
            sources=(Evidence(kind="semantic", title="Guia", text="Texto"),),
            profile_applied={
                key: value
                for key, value in {
                    "degree": degree,
                    "degree_year": degree_year,
                    "academic_course": academic_course,
                }.items()
                if value
            },
        )
        self.question = response.question
        self.answer = response.answer
        self.plan = response.plan
        self.steps = response.steps
        self.coverage = response.coverage
        self.sources = response.sources
        self.clarification = response.clarification
        self.warnings = response.warnings
        self.used_fallback = response.used_fallback
        self.failure_reason = response.failure_reason
        self.profile_applied = response.profile_applied


class _FakeChatService:
    def __init__(self) -> None:
        self.requests = []

    def answer(self, request):
        self.requests.append(request)
        return _FakeEngineResponse(request.question, degree=request.degree, degree_year=request.degree_year, academic_course=request.where_course)


@unittest.skipUnless(FASTAPI_AVAILABLE, "fastapi no instalado")
class WebAppTests(unittest.TestCase):
    def setUp(self) -> None:
        from fastapi.testclient import TestClient
        from rag_app import web_app

        self.web_app = web_app
        self.fake_service = _FakeChatService()
        self.store = ConversationStore()
        web_app.app.dependency_overrides[web_app.get_query_engine] = lambda: self.fake_service
        web_app.app.dependency_overrides[web_app.get_store] = lambda: self.store
        self.client = TestClient(web_app.app)

    def tearDown(self) -> None:
        self.web_app.app.dependency_overrides.clear()

    def test_health(self) -> None:
        response = self.client.get("/api/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_chat_creates_conversation_and_passes_profile(self) -> None:
        response = self.client.post(
            "/api/chat",
            json={
                "message": "como se evalua robotica",
                "degree": "Grado en Ingenieria Informatica",
                "degree_year": "3",
                "academic_course": "2024-2025",
            },
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload["conversation_id"])
        self.assertEqual(payload["answer"], "Respuesta de prueba")
        self.assertEqual(payload["plan"]["complexity"], "simple")
        self.assertEqual(payload["coverage"]["status"], "partial")
        self.assertEqual(payload["sources"][0]["title"], "Guia")
        self.assertEqual(payload["profile_applied"]["degree"], "Grado en Ingenieria Informatica")
        self.assertEqual(payload["profile_applied"]["degree_year"], "3")
        self.assertEqual(payload["profile_applied"]["academic_course"], "2024-2025")
        self.assertEqual(self.fake_service.requests[0].degree, "Grado en Ingenieria Informatica")
        self.assertEqual(self.fake_service.requests[0].where_course, "2024-2025")
        self.assertTrue(self.fake_service.requests[0].use_final_llm)
        self.assertEqual(
            self.fake_service.requests[0].llm_max_context_chars,
            self.web_app.DEFAULT_LLM_MAX_CONTEXT_CHARS,
        )

    def test_profile_options_include_academic_courses(self) -> None:
        original = self.web_app.load_profile_options
        self.web_app.load_profile_options = lambda: ProfileOptions(
            degrees=[DegreeOption(name="Grado X", years=["1", "2"])],
            years=["1", "2"],
            academic_courses=["2023-2024", "2024-2025", "2025-2026"],
            default_academic_course="2025-2026",
        )
        try:
            response = self.client.get("/api/profile-options")
        finally:
            self.web_app.load_profile_options = original

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["academic_courses"], ["2023-2024", "2024-2025", "2025-2026"])
        self.assertEqual(payload["default_academic_course"], "2025-2026")

    def test_comparative_question_does_not_apply_profile_academic_course(self) -> None:
        response = self.client.post(
            "/api/chat",
            json={
                "message": "compara fisica i entre 2023-2024 y 2025-2026",
                "academic_course": "2025-2026",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertIsNone(self.fake_service.requests[0].where_course)

    def test_historical_question_does_not_apply_profile_academic_course(self) -> None:
        response = self.client.post(
            "/api/chat",
            json={
                "message": "como ha cambiado la evaluacion de bases de datos a lo largo de los cursos",
                "academic_course": "2025-2026",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertIsNone(self.fake_service.requests[0].where_course)

    def test_entity_comparison_keeps_profile_academic_course(self) -> None:
        response = self.client.post(
            "/api/chat",
            json={
                "message": "compara la evaluacion de bases de datos e inteligencia artificial",
                "academic_course": "2025-2026",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.fake_service.requests[0].where_course, "2025-2026")

    def test_chat_reuses_conversation(self) -> None:
        first = self.client.post("/api/chat", json={"message": "primera pregunta"}).json()
        second = self.client.post(
            "/api/chat",
            json={"message": "segunda pregunta", "conversation_id": first["conversation_id"]},
        ).json()

        self.assertEqual(second["conversation_id"], first["conversation_id"])
        conversation = self.store.get_or_create(first["conversation_id"])
        self.assertEqual(len(conversation.messages), 4)
        self.assertEqual(len(self.fake_service.requests[1].conversation_history), 2)
        self.assertEqual(self.fake_service.requests[1].conversation_history[0]["content"], "primera pregunta")

    def test_empty_message_returns_400(self) -> None:
        response = self.client.post("/api/chat", json={"message": "   "})

        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
