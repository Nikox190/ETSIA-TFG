from __future__ import annotations

from dataclasses import replace

from rag_app.query_engine.models import EngineRequest, QueryPlan, StepExecution, ToolResult
from rag_app.query_engine.tools import ToolContext, ToolRegistry


class PlanExecutor:
    def __init__(self, *, registry: ToolRegistry) -> None:
        self.registry = registry

    def execute(self, plan: QueryPlan, request: EngineRequest) -> tuple[StepExecution, ...]:
        prior: dict[str, ToolResult] = {}
        executions: list[StepExecution] = []
        for step in plan.steps:
            dependency_results = {key: prior[key] for key in step.depends_on if key in prior}
            context = ToolContext(
                question=request.question,
                prior_results={**prior, **dependency_results},
                semantic_top_k=request.semantic_top_k,
                tabular_limit=request.tabular_limit,
                degree=request.degree,
                degree_year=request.degree_year,
                where_course=request.where_course,
                where_codigo=request.where_codigo,
                where_titulacion=request.where_titulacion,
            )
            try:
                result = self.registry.get(step.tool).call(step.inputs, context)
            except Exception as exc:
                result = ToolResult(
                    tool=step.tool,
                    status="failed",
                    summary=f"La herramienta {step.tool} fallo.",
                    error=str(exc),
                    warnings=[str(exc)],
                    coverage="insufficient",
                )
            status = result.status
            completed_step = replace(step, status=status, summary=result.summary, warnings=tuple(result.warnings))
            executions.append(StepExecution(step=completed_step, result=result))
            prior[step.id] = result
            if step.output_key:
                prior[step.output_key] = result
        return tuple(executions)
