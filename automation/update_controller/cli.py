from __future__ import annotations

# CLI del controlador de actualizaciones: parsea opciones y muestra el resultado JSON.
# La CLI es deliberadamente fina: traduce argumentos a CliArgs, delega en runner.run
# y convierte el resultado estructurado en salida JSON y codigo de proceso.

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .runner import run


@dataclass(frozen=True)
class CliArgs:
    # Contrato interno entre la CLI y el runner; evita pasar argparse.Namespace
    # por todo el controlador y deja claros los switches operativos soportados.
    config: Path
    dry_run: bool
    force: bool
    cleanup_only: bool
    skip_cleanup: bool


def build_parser() -> argparse.ArgumentParser:
    # Define una ejecucion one-shot: el scheduling decide si toca ejecutar, pero
    # este proceso no queda residente como daemon.
    parser = argparse.ArgumentParser(
        prog="python -m automation.update_controller",
        description="Controlador one-shot de actualizaciones tabulares y semanticas.",
    )
    parser.add_argument(
        "--config",
        default="config/update.toml",
        type=Path,
        help="Ruta del TOML de configuracion. Por defecto: config/update.toml.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Evalua y reporta sin mutar datos finales.")
    parser.add_argument("--force", action="store_true", help="Ignora la decision de scheduling.")
    parser.add_argument("--cleanup-only", action="store_true", help="Ejecuta solo limpieza y termina.")
    parser.add_argument("--skip-cleanup", action="store_true", help="Omite limpieza previa.")
    return parser


def parse_args(argv: Sequence[str] | None = None) -> CliArgs:
    args = build_parser().parse_args(argv)
    # Se normalizan booleanos y Path en una estructura inmutable para facilitar
    # tests y llamadas desde __main__ sin depender de argparse.
    return CliArgs(
        config=args.config,
        dry_run=bool(args.dry_run),
        force=bool(args.force),
        cleanup_only=bool(args.cleanup_only),
        skip_cleanup=bool(args.skip_cleanup),
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    # Logging basico a consola; runner.setup_file_logging anade despues el log a fichero.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    result = run(args)
    # El JSON impreso es la interfaz principal para automatizaciones externas
    # que llamen al controlador desde cron, tareas programadas o scripts.
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2, default=str))
    if result.status in {"ok", "partial", "skipped_schedule", "skipped_locked"}:
        return 0
    return 1
