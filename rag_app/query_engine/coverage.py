from __future__ import annotations

from rag_app.query_engine.models import CoverageReport, StepExecution


class CoverageVerifier:
    def verify(self, steps: tuple[StepExecution, ...]) -> CoverageReport:
        if not steps:
            return CoverageReport(status="insufficient", explanation="No se ejecuto ningun paso de recuperacion.")
        useful_steps = [item for item in steps if item.step.tool != "verify_coverage"]
        if useful_steps and all(item.result.tool == "answer_static_app_info" and item.result.quality == "exact" for item in useful_steps):
            return CoverageReport(status="complete", explanation="Respuesta estatica cubierta por informacion del asistente.")
        failed = [item for item in steps if item.result.status == "failed"]
        if failed:
            return CoverageReport(
                status="partial",
                explanation=f"{len(failed)} paso(s) fallaron; la respuesta puede estar incompleta.",
            )
        ambiguous = [item for item in steps if item.result.quality == "ambiguous" or item.result.result_type == "clarification"]
        if ambiguous:
            return CoverageReport(status="partial", explanation="Hay ambiguedad y hace falta concretar algun filtro.")
        insufficient_operator = [
            item for item in useful_steps
            if item.result.coverage == "insufficient"
            or item.result.quality == "none"
            or item.result.result_type in {"insufficient", "no_evidence"}
            or (item.step.tool in {"compare", "aggregate", "rank"} and item.result.quality == "none")
            or _only_missing_course_rows(item)
        ]
        if _schedule_or_exam_answered_with_rows(useful_steps):
            insufficient_operator = [item for item in insufficient_operator if item.step.tool != "resolve_entities"]
        answered = [item for item in useful_steps if item.result.has_data and item.result.quality in {"exact", "partial", "broad"} and not _only_missing_course_rows(item)]
        if insufficient_operator and answered:
            return CoverageReport(status="partial", explanation="Algunas partes se respondieron, pero faltan operadores o evidencias para completar la consulta.")
        if insufficient_operator and not answered:
            return CoverageReport(status="insufficient", explanation="No hay evidencia u operador suficiente para responder la intencion principal.")
        no_data = [item for item in useful_steps if not item.result.has_data]
        if len(no_data) == len(useful_steps):
            return CoverageReport(status="insufficient", explanation="No se encontro evidencia suficiente para responder.")
        none = [item for item in useful_steps if item.result.quality == "none"]
        if none and len(none) == len(useful_steps):
            return CoverageReport(status="insufficient", explanation="Las herramientas no encontraron evidencia util.")
        partial = [
            item for item in steps
            if item.step.tool != "resolve_entities" and (item.result.coverage == "partial" or item.result.status == "partial")
        ]
        if partial:
            missing = []
            for item in partial:
                missing.extend(item.result.missing)
            suffix = f" Falta: {', '.join(dict.fromkeys(missing))}." if missing else ""
            return CoverageReport(status="partial", explanation=f"Se encontro evidencia, pero la cobertura no es completa.{suffix}")
        return CoverageReport(status="complete", explanation="Los pasos ejecutados aportan evidencia suficiente.")


def _only_missing_course_rows(item: StepExecution) -> bool:
    result = item.result
    if result.result_type != "comparison" or not result.rows:
        return False
    saw_real_value = False
    for row in result.rows:
        values = row.get("valores")
        if not isinstance(values, list) or not values:
            return False
        for value in values:
            if "sin evidencia recuperada" not in str(value).lower():
                saw_real_value = True
    return not saw_real_value


def _schedule_or_exam_answered_with_rows(steps: list[StepExecution]) -> bool:
    return any(
        item.step.tool in {"search_schedules", "search_exams"}
        and item.result.result_type in {"schedule", "exam"}
        and item.result.rows
        and item.result.coverage == "complete"
        and item.result.quality in {"exact", "partial"}
        for item in steps
    )
