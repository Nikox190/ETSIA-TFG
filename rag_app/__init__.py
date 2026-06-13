"""RAG prototype for ETSIA tabular and semantic data."""

# Paquete principal del asistente RAG: retrieval, respuesta, API y CLI.
# El flujo normal entra por web_app.py o cli.py, pasa por RagChatService,
# recupera contexto en retrieval.py y termina en answering.py o llm.py.
