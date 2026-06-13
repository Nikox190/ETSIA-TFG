from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from rag_app.clarification import ClarificationRequest


PlanComplexity = Literal["simple", "composite", "comparative", "aggregate", "historical", "exploratory"]
StepStatus = Literal["pending", "ok", "partial", "failed", "skipped"]
CoverageStatus = Literal["complete", "partial", "insufficient"]
EvidenceKind = Literal["tabular", "semantic", "system", "derived"]
ResultType = Literal[
    "academic_context",
    "titulacion_list",
    "entity_resolution",
    "multi_entity_resolution",
    "schedule",
    "exam",
    "calendar_event",
    "calendar_count",
    "policy_deadline",
    "guide_section",
    "professor_list",
    "signal_extraction",
    "subject_list",
    "subject_count",
    "aggregate",
    "comparison",
    "ranked_list",
    "clarification",
    "no_evidence",
    "insufficient",
    "general",
]
IntentKind = Literal[
    "schedule",
    "exam",
    "professors",
    "evaluation",
    "bibliography",
    "competencies",
    "contents",
    "methodology",
    "software_tools",
    "policy",
    "list",
    "count",
    "calendar",
    "availability",
    "compare",
    "rank",
    "general",
]
QualityStatus = Literal["exact", "ambiguous", "broad", "partial", "none"]
PlannerStatus = Literal["llm", "repaired", "deterministic"]
RetrievalStatus = Literal["exact", "ambiguous", "partial", "none"]
AnswerStatus = Literal["deterministic", "llm_polished", "insufficient"]


@dataclass(slots=True, frozen=True)
class EngineRequest:
    question: str
    use_llm: bool = True
    semantic_top_k: int = 5
    tabular_limit: int = 25
    degree: str | None = None
    degree_year: str | None = None
    where_course: str | None = None
    where_codigo: str | None = None
    where_titulacion: str | None = None
    conversation_history: tuple[dict[str, str], ...] = ()
    pending_clarification: Any | None = None
    max_plan_steps: int = 12
    max_repair_attempts: int = 2
    use_final_llm: bool = True
    llm_max_context_chars: int = 12000


@dataclass(slots=True, frozen=True)
class Evidence:
    kind: EvidenceKind
    title: str
    text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    rows: list[dict[str, Any]] = field(default_factory=list)
    source_url: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True, frozen=True)
class PlanStep:
    id: str
    tool: str
    inputs: dict[str, Any] = field(default_factory=dict)
    depends_on: tuple[str, ...] = ()
    output_key: str | None = None
    required_fields: tuple[str, ...] = ()
    status: StepStatus = "pending"
    summary: str = ""
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True, frozen=True)
class QueryPlan:
    question: str
    complexity: PlanComplexity
    steps: tuple[PlanStep, ...]
    answer_contract: str = "answer_with_evidence"
    coverage_policy: CoverageStatus = "partial"
    planner: str = "llm"
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True, frozen=True)
class ToolResult:
    tool: str
    status: StepStatus
    summary: str = ""
    result_type: ResultType = "general"
    intent: IntentKind = "general"
    data: dict[str, Any] = field(default_factory=dict)
    rows: list[dict[str, Any]] = field(default_factory=list)
    contexts: list[dict[str, Any]] = field(default_factory=list)
    entities: dict[str, Any] = field(default_factory=dict)
    evidence: list[Evidence] = field(default_factory=list)
    quality: QualityStatus = "partial"
    missing: list[str] = field(default_factory=list)
    coverage: CoverageStatus = "partial"
    warnings: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def has_data(self) -> bool:
        return bool(self.data or self.rows or self.contexts or self.entities or self.evidence)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True, frozen=True)
class StepExecution:
    step: PlanStep
    result: ToolResult

    def to_dict(self) -> dict[str, Any]:
        return {"step": self.step.to_dict(), "result": self.result.to_dict()}


@dataclass(slots=True, frozen=True)
class CoverageReport:
    status: CoverageStatus
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True, frozen=True)
class EngineResponse:
    question: str
    answer: str
    plan: QueryPlan
    steps: tuple[StepExecution, ...]
    coverage: CoverageReport
    deterministic_answer: str = ""
    retrieved_context: str = ""
    llm_final_answer: str | None = None
    llm_final_used_fallback: bool = False
    llm_final_failure_reason: str | None = None
    llm_final_provider: str | None = None
    llm_final_model: str | None = None
    sources: tuple[Evidence, ...] = ()
    clarification: ClarificationRequest | dict[str, Any] | None = None
    warnings: tuple[str, ...] = ()
    planner_status: PlannerStatus = "llm"
    planner_warning: str | None = None
    retrieval_status: RetrievalStatus = "partial"
    answer_status: AnswerStatus = "deterministic"
    used_fallback: bool = False
    failure_reason: str | None = None
    profile_applied: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "deterministic_answer": self.deterministic_answer,
            "retrieved_context": self.retrieved_context,
            "llm_final_answer": self.llm_final_answer,
            "llm_final_used_fallback": self.llm_final_used_fallback,
            "llm_final_failure_reason": self.llm_final_failure_reason,
            "llm_final_provider": self.llm_final_provider,
            "llm_final_model": self.llm_final_model,
            "plan": self.plan.to_dict(),
            "steps": [item.to_dict() for item in self.steps],
            "coverage": self.coverage.to_dict(),
            "sources": [item.to_dict() for item in self.sources],
            "clarification": self.clarification,
            "warnings": list(self.warnings),
            "planner_status": self.planner_status,
            "planner_warning": self.planner_warning,
            "retrieval_status": self.retrieval_status,
            "answer_status": self.answer_status,
            "used_fallback": self.used_fallback,
            "failure_reason": self.failure_reason,
            "profile_applied": dict(self.profile_applied),
        }
