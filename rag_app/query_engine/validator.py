from __future__ import annotations

from dataclasses import replace

from rag_app.query_engine.models import EngineRequest, PlanStep, QueryPlan
from rag_app.query_engine.tools import ToolRegistry


VALID_COMPLEXITIES = {"simple", "composite", "comparative", "aggregate", "historical", "exploratory"}
VALID_COVERAGE = {"complete", "partial", "insufficient"}
TOOL_ALIASES = {
    "search_subjects": "list_subjects",
    "search_calendar": "search_calendar_events",
}


class PlanValidationError(ValueError):
    pass


class PlanValidator:
    def __init__(self, *, registry: ToolRegistry) -> None:
        self.registry = registry

    def validate(self, plan: QueryPlan, request: EngineRequest) -> QueryPlan:
        if plan.complexity not in VALID_COMPLEXITIES:
            raise PlanValidationError(f"Complejidad no valida: {plan.complexity}")
        if plan.coverage_policy not in VALID_COVERAGE:
            raise PlanValidationError(f"Politica de cobertura no valida: {plan.coverage_policy}")
        if not plan.steps:
            raise PlanValidationError("El plan no contiene pasos.")
        if len(plan.steps) > request.max_plan_steps:
            raise PlanValidationError(f"El plan tiene demasiados pasos: {len(plan.steps)}")

        seen_ids: set[str] = set()
        dependency_aliases: dict[str, str] = {}
        normalized_steps: list[PlanStep] = []
        for index, step in enumerate(plan.steps, start=1):
            step_id = step.id.strip() or f"step_{index}"
            tool = TOOL_ALIASES.get(step.tool, step.tool)
            if step_id in seen_ids:
                raise PlanValidationError(f"Paso duplicado: {step_id}")
            if step_id in dependency_aliases:
                raise PlanValidationError(f"Identificador de paso colisiona con output_key previo: {step_id}")
            if tool not in self.registry.names():
                raise PlanValidationError(f"Herramienta no permitida: {step.tool}")
            missing = [item for item in step.depends_on if item not in dependency_aliases]
            if missing:
                raise PlanValidationError(f"Dependencias invalidas en {step_id}: {', '.join(missing)}")
            normalized_depends_on = tuple(dependency_aliases[item] for item in step.depends_on)
            output_key = (step.output_key or step_id).strip() or step_id
            if output_key in dependency_aliases and dependency_aliases[output_key] != step_id:
                raise PlanValidationError(f"output_key duplicado: {output_key}")
            normalized_steps.append(
                replace(
                    step,
                    id=step_id,
                    tool=tool,
                    output_key=output_key,
                    depends_on=normalized_depends_on,
                    required_fields=tuple(step.required_fields),
                )
            )
            seen_ids.add(step_id)
            dependency_aliases[step_id] = step_id
            dependency_aliases[output_key] = step_id

        return replace(plan, question=request.question, steps=tuple(normalized_steps))
