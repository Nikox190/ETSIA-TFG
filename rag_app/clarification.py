from __future__ import annotations

# Modelos para pedir aclaraciones cuando una asignatura aparece en varias titulaciones.
# query_filters.py los crea, chat_service.py los conserva entre turnos y web_app.py
# los serializa para que el frontend muestre opciones elegibles al usuario.

from dataclasses import dataclass


@dataclass(slots=True, frozen=True)
class ClarificationOption:
    # Opcion concreta que permite fijar asignatura+titulacion antes de recuperar contexto.
    codigo_asignatura: str
    nombre_asignatura: str
    titulacion_nombre: str
    curso_academico: str | None = None


@dataclass(slots=True, frozen=True)
class ClarificationRequest:
    # Peticion pendiente asociada a la pregunta original; la siguiente respuesta
    # del usuario se interpreta como seleccion si coincide con una opcion.
    kind: str
    question: str
    message: str
    options: tuple[ClarificationOption, ...]
