from __future__ import annotations

from pathlib import Path

from rag_app.config import DEFAULT_CHROMA_COLLECTION, DEFAULT_CHROMA_PERSIST_DIR, DEFAULT_SEMANTIC_MANIFEST_PATH
from rag_app.embeddings import EmbeddingSpec, default_embedding_spec
from rag_app.llm import OllamaConfig
from rag_app.query_engine.coverage import CoverageVerifier
from rag_app.query_engine.executor import PlanExecutor
from rag_app.query_engine.final_answer import FinalAnswerGenerator, build_retrieved_context
from rag_app.query_engine.models import EngineRequest, EngineResponse, Evidence, QueryPlan, StepExecution
from rag_app.query_engine.planner import OllamaTextClient, QueryPlanner, fallback_plan
from rag_app.query_engine.semantic_validator import PlanSemanticValidator
from rag_app.query_engine.synthesizer import AnswerSynthesizer, _sanitize_user_visible_answer
from rag_app.query_engine.tools import ToolRegistry, build_default_registry
from rag_app.query_engine.validator import PlanValidationError, PlanValidator


class AcademicQueryEngine:
    def __init__(
        self,
        *,
        registry: ToolRegistry | None = None,
        planner: QueryPlanner | None = None,
        validator: PlanValidator | None = None,
        executor: PlanExecutor | None = None,
        coverage_verifier: CoverageVerifier | None = None,
        synthesizer: AnswerSynthesizer | None = None,
        final_answer_generator: FinalAnswerGenerator | None = None,
        semantic_validator: PlanSemanticValidator | None = None,
        chroma_persist_dir: Path = DEFAULT_CHROMA_PERSIST_DIR,
        chroma_collection: str = DEFAULT_CHROMA_COLLECTION,
        embedding_spec: EmbeddingSpec | None = None,
        llm_config: OllamaConfig | None = None,
    ) -> None:
        self.registry = registry or build_default_registry(
            chroma_persist_dir=chroma_persist_dir,
            chroma_collection=chroma_collection,
            embedding_spec=embedding_spec or default_embedding_spec(),
        )
        planner_client = OllamaTextClient(llm_config) if llm_config is not None else None
        self.planner = planner or QueryPlanner(registry=self.registry, llm_client=planner_client)
        self.validator = validator or PlanValidator(registry=self.registry)
        self.executor = executor or PlanExecutor(registry=self.registry)
        self.coverage_verifier = coverage_verifier or CoverageVerifier()
        self.synthesizer = synthesizer or AnswerSynthesizer()
        self.final_answer_generator = final_answer_generator
        if self.final_answer_generator is None and llm_config is not None:
            self.final_answer_generator = FinalAnswerGenerator(
                client=OllamaTextClient(llm_config),
                provider="ollama",
                model=llm_config.model,
            )
        self.semantic_validator = semantic_validator or PlanSemanticValidator()

    def answer(self, request: EngineRequest) -> EngineResponse:
        question = request.question.strip()
        if not question:
            raise ValueError("La pregunta no puede estar vacia.")
        request = EngineRequest(
            question=question,
            use_llm=request.use_llm,
            semantic_top_k=request.semantic_top_k,
            tabular_limit=request.tabular_limit,
            degree=request.degree,
            degree_year=request.degree_year,
            where_course=request.where_course,
            where_codigo=request.where_codigo,
            where_titulacion=request.where_titulacion,
            conversation_history=request.conversation_history,
            pending_clarification=request.pending_clarification,
            max_plan_steps=request.max_plan_steps,
            max_repair_attempts=request.max_repair_attempts,
            use_final_llm=request.use_final_llm,
            llm_max_context_chars=request.llm_max_context_chars,
        )
        warnings: list[str] = []
        failure_reason: str | None = None
        used_fallback = False
        planner_status = "llm"
        planner_warning: str | None = None

        plan = self.planner.plan(request)
        try:
            plan = self.validator.validate(plan, request)
        except PlanValidationError as exc:
            failure_reason = str(exc)
            warnings.append(f"Plan rechazado: {exc}")
            used_fallback = True
            planner_status = "deterministic"
            planner_warning = str(exc)
            plan = self.validator.validate(fallback_plan(request, warning=f"Plan LLM rechazado: {exc}"), request)

        semantic_validation = self.semantic_validator.validate(plan, request)
        if semantic_validation.replacement_reason:
            warnings.append(f"Plan reparado semanticamente: {semantic_validation.replacement_reason}")
            planner_status = "repaired" if planner_status == "llm" else planner_status
            planner_warning = planner_warning or semantic_validation.replacement_reason
            plan = self.validator.validate(
                fallback_plan(request, warning=f"Plan semanticamente invalido: {semantic_validation.replacement_reason}"),
                request,
            )

        if plan.planner == "fallback":
            used_fallback = True
            planner_status = "deterministic"
            planner_warning = planner_warning or "; ".join(plan.warnings) or None
            warnings.extend(plan.warnings)

        steps = self.executor.execute(plan, request)
        coverage = self.coverage_verifier.verify(steps)
        sources = tuple(_unique_sources(_collect_sources(steps)))
        deterministic_answer = self.synthesizer.synthesize(question=question, plan=plan, steps=steps, coverage=coverage)
        retrieved_context = build_retrieved_context(
            question=question,
            plan=plan,
            steps=steps,
            coverage=coverage,
            max_chars=request.llm_max_context_chars,
        )
        answer = deterministic_answer
        llm_final_answer: str | None = None
        llm_final_used_fallback = False
        llm_final_failure_reason: str | None = None
        llm_final_provider: str | None = None
        llm_final_model: str | None = None
        answer_status = "insufficient" if coverage.status == "insufficient" else "deterministic"
        if request.use_final_llm:
            if self.final_answer_generator is None:
                llm_final_used_fallback = True
                llm_final_failure_reason = "No se configuro generador LLM final."
            else:
                final_result = self.final_answer_generator.generate(
                    question=question,
                    plan=plan,
                    steps=steps,
                    coverage=coverage,
                    deterministic_answer=deterministic_answer,
                    max_context_chars=request.llm_max_context_chars,
                )
                answer = final_result.text
                llm_final_answer = final_result.text if not final_result.used_fallback else None
                llm_final_used_fallback = final_result.used_fallback
                llm_final_failure_reason = final_result.failure_reason
                llm_final_provider = final_result.provider
                llm_final_model = final_result.model
                if not final_result.used_fallback:
                    answer_status = "llm_polished"
        retrieval_status = _retrieval_status(steps)
        warnings.extend(_step_warnings(steps))
        answer = _sanitize_user_visible_answer(answer)
        deterministic_answer = _sanitize_user_visible_answer(deterministic_answer)
        return EngineResponse(
            question=question,
            answer=answer,
            plan=plan,
            steps=steps,
            coverage=coverage,
            deterministic_answer=deterministic_answer,
            retrieved_context=retrieved_context,
            llm_final_answer=llm_final_answer,
            llm_final_used_fallback=llm_final_used_fallback,
            llm_final_failure_reason=llm_final_failure_reason,
            llm_final_provider=llm_final_provider,
            llm_final_model=llm_final_model,
            sources=sources,
            warnings=tuple(dict.fromkeys(warnings)),
            planner_status=planner_status,  # type: ignore[arg-type]
            planner_warning=planner_warning,
            retrieval_status=retrieval_status,  # type: ignore[arg-type]
            answer_status=answer_status,  # type: ignore[arg-type]
            used_fallback=used_fallback,
            failure_reason=failure_reason,
            profile_applied=_profile_applied(request),
        )


def _collect_sources(steps) -> list[Evidence]:
    sources: list[Evidence] = []
    for item in steps:
        sources.extend(item.result.evidence)
    return sources


def _unique_sources(sources: list[Evidence]) -> list[Evidence]:
    unique: list[Evidence] = []
    seen: set[tuple[str, str, str | None]] = set()
    for item in sources:
        key = (item.kind, item.title, item.source_url)
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique


def _step_warnings(steps) -> list[str]:
    warnings: list[str] = []
    for item in steps:
        warnings.extend(item.result.warnings)
    return warnings


def _retrieval_status(steps: tuple[StepExecution, ...]) -> str:
    useful = [item.result for item in steps if item.step.tool != "verify_coverage"]
    if not useful:
        return "none"
    if any(item.quality == "ambiguous" or item.result_type == "clarification" for item in useful):
        return "ambiguous"
    if any(item.quality == "exact" for item in useful):
        return "exact"
    if any(item.has_data for item in useful):
        return "partial"
    return "none"


def _profile_applied(request: EngineRequest) -> dict[str, str]:
    profile: dict[str, str] = {}
    if request.degree:
        profile["degree"] = request.degree
    if request.degree_year:
        profile["degree_year"] = request.degree_year
    if request.where_course:
        profile["academic_course"] = request.where_course
    return profile
