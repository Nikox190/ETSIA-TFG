from __future__ import annotations

# Comprueba que el entorno local del RAG esta listo: Ollama, embeddings,
# base tabular, corpus semantico e indice ChromaDB.

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from rag_app.chroma_index import get_collection
from rag_app.config import (
    DEFAULT_CHROMA_COLLECTION,
    DEFAULT_CHROMA_PERSIST_DIR,
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_MODEL,
    DEFAULT_SEMANTIC_MANIFEST_PATH,
)
from rag_app.embeddings import default_embedding_spec, embedding_healthcheck
from tabular.health import check_tabular_health


DEFAULT_MODEL = DEFAULT_LLM_MODEL
DEFAULT_BASE_URL = DEFAULT_LLM_BASE_URL
DEFAULT_QUESTIONS_PATH = Path("data/real_eval/questions.txt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepara el entorno local del RAG: Ollama, modelo y embeddings.")
    parser.add_argument("--ollama-model", default=DEFAULT_MODEL)
    parser.add_argument("--ollama-base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--skip-warmup", action="store_true")
    parser.add_argument("--skip-embeddings-check", action="store_true")
    parser.add_argument("--skip-project-check", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_ollama_cli_available()
    ensure_ollama_server(args.ollama_base_url)
    ensure_ollama_model(args.ollama_model)
    if not args.skip_warmup:
        warm_model(args.ollama_base_url, args.ollama_model)
    if not args.skip_embeddings_check:
        check_local_embeddings()
    if not args.skip_project_check:
        check_project_ready()
    print("")
    print("Entorno listo.")
    print("Ya puedes lanzar directamente:")
    print(r".venv\Scripts\python.exe -m rag_app.real_eval --section semanticas --section hibridas --max-cases 15")
    print("O consultar una pregunta concreta:")
    print(r'.venv\Scripts\python.exe -m rag_app.cli "que dice la guia sobre evaluacion continua en robotica"')


def ensure_ollama_cli_available() -> None:
    if find_ollama_cli():
        return
    raise RuntimeError(
        "No encuentro `ollama` en PATH ni en la ruta habitual de Windows. "
        "Instala Ollama o anadelo al PATH antes de continuar."
    )


def find_ollama_cli() -> str | None:
    executable = shutil.which("ollama")
    if executable:
        return executable

    candidate_paths: list[Path] = []
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            candidate_paths.append(Path(local_app_data) / "Programs" / "Ollama" / "ollama.exe")

        for env_name in ("ProgramFiles", "ProgramFiles(x86)"):
            program_files = os.environ.get(env_name)
            if program_files:
                candidate_paths.append(Path(program_files) / "Ollama" / "ollama.exe")

    for candidate in candidate_paths:
        if candidate.is_file():
            prepend_to_process_path(candidate.parent)
            return str(candidate)

    return None


def prepend_to_process_path(directory: Path) -> None:
    directory_text = str(directory)
    path_parts = [part for part in os.environ.get("PATH", "").split(os.pathsep) if part]
    if not any(part.lower() == directory_text.lower() for part in path_parts):
        os.environ["PATH"] = os.pathsep.join([directory_text, *path_parts])


def ensure_ollama_server(base_url: str) -> None:
    if ollama_server_ready(base_url):
        print("Ollama ya esta levantado.")
        return
    print("Arrancando Ollama...")
    # En Windows se intenta lanzar Ollama desacoplado de la consola actual
    # para que el resto de comprobaciones pueda continuar.
    creationflags = 0
    for flag_name in ("DETACHED_PROCESS", "CREATE_NEW_PROCESS_GROUP", "CREATE_NO_WINDOW"):
        creationflags |= int(getattr(subprocess, flag_name, 0))
    subprocess.Popen(
        ["ollama", "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        creationflags=creationflags,
        cwd=Path.cwd(),
    )
    wait_for_ollama(base_url, timeout_seconds=30.0)
    print("Ollama levantado.")


def ollama_server_ready(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/api/tags", timeout=2.0) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def wait_for_ollama(base_url: str, *, timeout_seconds: float) -> None:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        if ollama_server_ready(base_url):
            return
        time.sleep(0.5)
    raise RuntimeError(f"Ollama no ha respondido en {timeout_seconds:.0f}s en {base_url}.")


def ensure_ollama_model(model_name: str) -> None:
    if model_available(model_name):
        print(f"Modelo de Ollama listo: {model_name}")
        return
    print(f"Descargando modelo de Ollama: {model_name}")
    completed = subprocess.run(["ollama", "pull", model_name], check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"No se pudo descargar el modelo `{model_name}` con `ollama pull`.")
    print(f"Modelo descargado: {model_name}")


def model_available(model_name: str) -> bool:
    completed = subprocess.run(
        ["ollama", "list"],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="ignore",
    )
    if completed.returncode != 0:
        return False
    lines = completed.stdout.splitlines()
    return any(line.split()[0] == model_name for line in lines if line.strip() and not line.lower().startswith("name"))


def warm_model(base_url: str, model_name: str) -> None:
    print(f"Calentando modelo: {model_name}")
    payload = json.dumps(
        {
            "model": model_name,
            "prompt": "Responde solo: ok",
            "stream": False,
            "keep_alive": "30m",
            "options": {"temperature": 0, "num_predict": 4},
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60.0) as response:
            if response.status != 200:
                raise RuntimeError(f"Ollama devolvio estado HTTP {response.status} durante el warmup.")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"No se pudo calentar el modelo `{model_name}` en Ollama.") from exc
    print("Modelo caliente.")


def check_local_embeddings() -> None:
    print("Comprobando embeddings locales en cache...")
    spec = default_embedding_spec()
    embedding_healthcheck(spec)
    print(f"Embeddings listos: {spec.model_name}")


def check_project_ready() -> None:
    print("Comprobando artefactos del proyecto...")
    tabular = check_tabular_health()
    if not tabular.ok:
        raise RuntimeError(f"Base tabular MySQL no disponible: {tabular.checks}")
    ensure_file_exists(DEFAULT_SEMANTIC_MANIFEST_PATH, "Manifest semantico")
    ensure_file_exists(DEFAULT_QUESTIONS_PATH, "Preguntas de real_eval")
    ensure_chroma_index_ready()
    print("Proyecto listo para consultas RAG.")


def ensure_file_exists(path: Path, label: str) -> None:
    if path.exists():
        return
    raise RuntimeError(f"{label} no encontrado en `{path}`.")


def ensure_chroma_index_ready() -> None:
    print("Validando indice ChromaDB...")
    if not DEFAULT_CHROMA_PERSIST_DIR.exists():
        raise RuntimeError(
            "No existe la carpeta del indice ChromaDB. "
            "Reconstruyelo con `.venv\\Scripts\\python.exe -m rag_app.chroma_index build`."
        )
    spec = default_embedding_spec()
    collection = get_collection(DEFAULT_CHROMA_PERSIST_DIR, DEFAULT_CHROMA_COLLECTION)
    indexed_count = collection.count()
    if indexed_count <= 0:
        raise RuntimeError(
            "La coleccion ChromaDB existe pero esta vacia. "
            "Reconstruyela con `.venv\\Scripts\\python.exe -m rag_app.chroma_index build`."
        )
    metadata = dict(collection.metadata or {})
    expected_signature = spec.signature
    actual_signature = str(metadata.get("embedding_signature") or "").strip()
    # La firma evita consultar un indice creado con otro modelo de embeddings.
    if actual_signature and actual_signature != expected_signature:
        raise RuntimeError(
            f"El indice ChromaDB usa `{actual_signature}` y el proyecto espera `{expected_signature}`. "
            "Reindexa o ajusta la configuracion de embeddings."
        )
    print(f"Indice ChromaDB listo: {indexed_count} chunks en `{DEFAULT_CHROMA_COLLECTION}`.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise SystemExit(1)
