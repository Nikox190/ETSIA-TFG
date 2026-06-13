from project_paths import PROJECT_ROOT

# Constantes de configuracion compartidas por CLI, API, indice y lanzadores.
# Mantiene rutas y parametros por defecto en un unico lugar.
# Estos valores conectan las piezas principales: ChromaDB para retrieval semantico,
# manifest.json para inferir cursos/asignaturas y Ollama para la generacion local.


# Indice sqlite legacy usado por vector_store.py; el camino principal actual usa Chroma.
DEFAULT_INDEX_PATH = PROJECT_ROOT / "rag_index.sqlite"
# Carpeta persistente y coleccion que comparten chroma_index.py, semantic.py y web_app.py.
DEFAULT_CHROMA_PERSIST_DIR = PROJECT_ROOT / "data" / "vector_db" / "chroma"
DEFAULT_CHROMA_COLLECTION = "semantic_corpus"
# Manifiesto producido por scrapper.semantic.pipeline y consumido por filtros/chunking.
DEFAULT_SEMANTIC_MANIFEST_PATH = PROJECT_ROOT / "data" / "guias_docentes" / "manifest.json"
# Defaults del LLM local; RagChatService los usa solo si la llamada solicita use_llm.
DEFAULT_LLM_PROVIDER = "ollama"
DEFAULT_LLM_MODEL = "qwen2.5:7b"
DEFAULT_LLM_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_LLM_TIMEOUT_SECONDS = 120.0
DEFAULT_LLM_KEEP_ALIVE = "30m"
DEFAULT_LLM_MAX_CONTEXT_CHARS = 12000
