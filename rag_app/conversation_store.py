from __future__ import annotations

# Almacen en memoria de conversaciones web y aclaraciones pendientes.
# Lo consume rag_app.web_app entre turnos de un mismo usuario.
# No persiste en disco: esta pensado para sesiones web ligeras y para mantener
# el historial reciente que llm.py incluye en el prompt.

from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4


@dataclass(slots=True, frozen=True)
class ChatMessage:
    # Mensaje minimo que viaja de ConversationStore a ChatRequest.conversation_history.
    role: str
    content: str
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass(slots=True)
class Conversation:
    # Estado por conversacion: historial corto y una posible aclaracion activa.
    conversation_id: str
    messages: list[ChatMessage] = field(default_factory=list)
    pending_clarification: Any | None = None


class ConversationStore:
    def __init__(self, *, max_conversations: int = 100, max_messages: int = 50) -> None:
        # OrderedDict permite comportamiento LRU: cada get_or_create mueve la conversacion al final.
        self.max_conversations = max_conversations
        self.max_messages = max_messages
        self._conversations: OrderedDict[str, Conversation] = OrderedDict()

    def get_or_create(self, conversation_id: str | None = None) -> Conversation:
        # Si llega un id conocido se reutiliza el estado; si no, se abre nueva sesion.
        if conversation_id and conversation_id in self._conversations:
            conversation = self._conversations.pop(conversation_id)
            self._conversations[conversation_id] = conversation
            return conversation
        return self._create()

    def append_turn(
        self,
        conversation_id: str,
        *,
        user_message: str,
        assistant_message: str,
        pending_clarification: Any | None = None,
    ) -> Conversation:
        # web_app.py llama aqui despues de recibir ChatResponse para que la
        # siguiente pregunta tenga historial y, si aplica, aclaracion pendiente.
        conversation = self.get_or_create(conversation_id)
        conversation.messages.append(ChatMessage(role="user", content=user_message))
        conversation.messages.append(ChatMessage(role="assistant", content=assistant_message))
        # La aclaracion pendiente se sustituye en cada turno para que solo
        # permanezca activa la ultima decision del servicio RAG.
        conversation.pending_clarification = pending_clarification
        if len(conversation.messages) > self.max_messages:
            conversation.messages = conversation.messages[-self.max_messages :]
        return conversation

    def _create(self) -> Conversation:
        # Evita crecimiento indefinido expulsando la conversacion menos usada.
        conversation_id = str(uuid4())
        conversation = Conversation(conversation_id=conversation_id)
        self._conversations[conversation_id] = conversation
        while len(self._conversations) > self.max_conversations:
            self._conversations.popitem(last=False)
        return conversation
