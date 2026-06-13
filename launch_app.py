from __future__ import annotations

# Orquesta el arranque local completo: prepara Ollama/proyecto,
# levanta backend y frontend, y abre la aplicacion en el navegador.

import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

from start_local_rag import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    check_local_embeddings,
    check_project_ready,
    ensure_ollama_cli_available,
    ensure_ollama_model,
    ensure_ollama_server,
    warm_model,
)


PROJECT_ROOT = Path(__file__).resolve().parent
BACKEND_HOST = "127.0.0.1"
BACKEND_PORT = 8000
FRONTEND_HOST = "127.0.0.1"
FRONTEND_PORT = 5173
BACKEND_URL = f"http://{BACKEND_HOST}:{BACKEND_PORT}"
FRONTEND_URL = f"http://{FRONTEND_HOST}:{FRONTEND_PORT}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Lanza ETSIA Chat en local: Ollama, backend, frontend y navegador."
    )
    parser.add_argument("--ollama-model", default=DEFAULT_MODEL)
    parser.add_argument("--ollama-base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--skip-warmup", action="store_true")
    parser.add_argument("--skip-embeddings-check", action="store_true")
    parser.add_argument("--skip-project-check", action="store_true")
    parser.add_argument("--backend-only", action="store_true", help="No arranca el frontend Vite.")
    parser.add_argument("--no-browser", action="store_true", help="No abre el navegador automaticamente.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    processes: list[subprocess.Popen] = []

    try:
        print("")
        print("== ETSIA Chat ==")
        print("Preparando entorno local...")
        ensure_running_from_project_root()
        prepare_ollama(args)
        prepare_project(args)

        # Reutiliza solo backends que esten realmente listos. Si hay un backend
        # vivo pero sin entorno MySQL, se reinicia para heredar mysql_env.bat.
        backend_was_running = backend_project_ready()
        if backend_was_running:
            print(f"Backend ya disponible en {BACKEND_URL}.")
        else:
            if backend_health_responds():
                restart_stale_backend_if_needed()
            else:
                ensure_backend_port_available()
            processes.append(start_backend())
            wait_for_url(f"{BACKEND_URL}/api/health", "backend", timeout_seconds=45.0)
            wait_for_project_ready(timeout_seconds=45.0)
            print(f"Backend listo en {BACKEND_URL}.")

        target_url = BACKEND_URL
        if not args.backend_only:
            frontend_was_running = frontend_ready()
            if frontend_was_running:
                print(f"Frontend ya disponible en {FRONTEND_URL}.")
            else:
                ensure_frontend_port_available()
                processes.append(start_frontend())
                wait_for_url(FRONTEND_URL, "frontend", timeout_seconds=60.0)
                print(f"Frontend listo en {FRONTEND_URL}.")
            target_url = FRONTEND_URL

        if not args.no_browser:
            print(f"Abriendo navegador: {target_url}")
            webbrowser.open(target_url)

        print("")
        print("Aplicacion lista.")
        print("Deja esta ventana abierta mientras uses ETSIA Chat.")
        print("Pulsa Ctrl+C para cerrar los procesos arrancados por este lanzador.")
        wait_until_interrupted()
        return 0
    except KeyboardInterrupt:
        print("")
        print("Cerrando...")
        return 0
    except Exception as exc:
        print("")
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    finally:
        stop_processes(processes)


def ensure_running_from_project_root() -> None:
    if not (PROJECT_ROOT / "rag_app").is_dir() or not (PROJECT_ROOT / "web").is_dir():
        raise RuntimeError(
            "No encuentro las carpetas esperadas del proyecto. "
            "Ejecuta este lanzador desde la raiz de PythonProject."
        )


def prepare_ollama(args: argparse.Namespace) -> None:
    print("Comprobando Ollama...")
    ensure_ollama_cli_available()
    ensure_ollama_server(args.ollama_base_url)
    ensure_ollama_model(args.ollama_model)
    if not args.skip_warmup:
        warm_model(args.ollama_base_url, args.ollama_model)


def prepare_project(args: argparse.Namespace) -> None:
    if not args.skip_embeddings_check:
        check_local_embeddings()
    if not args.skip_project_check:
        check_project_ready()


def start_backend() -> subprocess.Popen:
    print(f"Arrancando backend en {BACKEND_URL}...")
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "rag_app.web_app:app",
            "--host",
            BACKEND_HOST,
            "--port",
            str(BACKEND_PORT),
        ],
        cwd=PROJECT_ROOT,
    )


def start_frontend() -> subprocess.Popen:
    npm = shutil.which("npm.cmd") or shutil.which("npm")
    if not npm:
        raise RuntimeError(
            "No encuentro npm. Instala Node.js o ejecuta solo el backend con "
            "`.venv\\Scripts\\python.exe launch_app.py --backend-only`."
        )
    if not (PROJECT_ROOT / "web" / "node_modules").is_dir():
        raise RuntimeError(
            "Faltan dependencias del frontend. Ejecuta `preparar_app.bat` una vez y vuelve a abrir la app."
        )
    print(f"Arrancando frontend en {FRONTEND_URL}...")
    return subprocess.Popen(
        [npm, "run", "dev", "--", "--host", FRONTEND_HOST, "--port", str(FRONTEND_PORT)],
        cwd=PROJECT_ROOT / "web",
    )


def backend_ready() -> bool:
    return backend_project_ready()


def backend_health_responds() -> bool:
    return url_ready(f"{BACKEND_URL}/api/health")


def backend_project_ready() -> bool:
    payload = read_json_url(f"{BACKEND_URL}/api/ready")
    return bool(payload and payload.get("ready") is True)


def frontend_ready() -> bool:
    return url_ready(FRONTEND_URL)


def ensure_backend_port_available() -> None:
    if port_responds(BACKEND_URL):
        raise RuntimeError(
            f"El puerto {BACKEND_PORT} esta ocupado, pero no responde como ETSIA Chat. "
            "Cierra el proceso que usa ese puerto o cambia el puerto manualmente."
        )


def restart_stale_backend_if_needed() -> None:
    if backend_project_ready():
        return
    pids = backend_listener_pids()
    if not pids:
        raise RuntimeError(
            f"El backend responde en {BACKEND_URL}, pero no encuentro el PID que escucha en el puerto {BACKEND_PORT}."
        )
    print(
        f"Backend existente en {BACKEND_URL} no esta listo. "
        f"Reiniciando proceso(s): {', '.join(str(pid) for pid in pids)}"
    )
    for pid in pids:
        terminate_process(pid)
    wait_for_port_free(BACKEND_URL, timeout_seconds=15.0)


def backend_listener_pids() -> list[int]:
    if sys.platform != "win32":
        raise RuntimeError("El reinicio automatico de backend stale solo esta implementado en Windows.")
    completed = subprocess.run(
        ["netstat", "-ano", "-p", "tcp"],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="ignore",
    )
    if completed.returncode != 0:
        raise RuntimeError("No se pudo ejecutar netstat para localizar el backend stale.")
    return parse_backend_listener_pids(completed.stdout, port=BACKEND_PORT)


def parse_backend_listener_pids(netstat_output: str, *, port: int) -> list[int]:
    pids: list[int] = []
    for raw_line in netstat_output.splitlines():
        parts = raw_line.split()
        if len(parts) < 5 or parts[0].lower() != "tcp":
            continue
        local_address = parts[1]
        state = parts[-2].upper()
        pid_text = parts[-1]
        if not ("LISTEN" in state or "ESCUCH" in state):
            continue
        if _address_port(local_address) != str(port):
            continue
        try:
            pid = int(pid_text)
        except ValueError:
            continue
        if pid not in pids:
            pids.append(pid)
    return pids


def _address_port(address: str) -> str:
    if address.startswith("[") and "]:" in address:
        return address.rsplit("]:", 1)[-1]
    return address.rsplit(":", 1)[-1]


def terminate_process(pid: int) -> None:
    completed = subprocess.run(["taskkill", "/PID", str(pid), "/F"], check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        details = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(f"No se pudo cerrar el backend stale con PID {pid}. {details}")


def ensure_frontend_port_available() -> None:
    if port_responds(FRONTEND_URL):
        raise RuntimeError(
            f"El puerto {FRONTEND_PORT} esta ocupado, pero no parece ser el frontend de ETSIA Chat. "
            "Cierra el proceso que usa ese puerto o ejecuta el frontend manualmente."
        )


def wait_for_url(url: str, label: str, *, timeout_seconds: float) -> None:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        if url_ready(url):
            return
        time.sleep(0.5)
    raise RuntimeError(f"No se pudo iniciar {label} en {url}.")


def wait_for_project_ready(*, timeout_seconds: float) -> None:
    deadline = time.time() + timeout_seconds
    last_payload: dict | None = None
    while time.time() < deadline:
        payload = read_json_url(f"{BACKEND_URL}/api/ready")
        if payload:
            last_payload = payload
        if payload and payload.get("ready") is True:
            return
        time.sleep(0.5)
    details = json.dumps(last_payload, ensure_ascii=False) if last_payload else "sin respuesta JSON"
    raise RuntimeError(f"No se pudo iniciar estado del proyecto en {BACKEND_URL}/api/ready. Ultimo estado: {details}")


def url_ready(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=2.0) as response:
            return 200 <= response.status < 500
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def read_json_url(url: str) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=2.0) as response:
            if not (200 <= response.status < 500):
                return None
            raw = response.read().decode("utf-8")
    except (urllib.error.URLError, TimeoutError, OSError):
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def port_responds(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(base_url, timeout=2.0):
            return True
    except urllib.error.HTTPError:
        return True
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def wait_for_port_free(base_url: str, *, timeout_seconds: float) -> None:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        if not port_responds(base_url):
            return
        time.sleep(0.25)
    raise RuntimeError(f"El puerto de {base_url} sigue ocupado tras cerrar el backend stale.")


def wait_until_interrupted() -> None:
    while True:
        time.sleep(1.0)


def stop_processes(processes: list[subprocess.Popen]) -> None:
    # Solo se cierran los procesos creados por este lanzador, no servicios
    # externos que ya estuvieran ocupando los puertos.
    for process in reversed(processes):
        if process.poll() is None:
            process.terminate()
    for process in reversed(processes):
        if process.poll() is None:
            try:
                process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                process.kill()


if __name__ == "__main__":
    raise SystemExit(main())
