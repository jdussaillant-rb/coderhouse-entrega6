"""CLI del orquestador multi-agente.

Uso::

    python main.py "Un cliente Pyme tuvo 2 h 10 min de caída en un mes de 30 días. ¿Qué crédito le corresponde?"
    python main.py --grafo        # imprime el diagrama Mermaid del grafo
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import openai

from base_conocimiento import BaseConocimiento, SinDocumentosError
from config import ConfiguracionInvalidaError, FaltaVariableError, Settings, crear_embeddings, crear_llm
from graph import Grafo, construir_grafo, ejecutar, formatear_traza, limite_de_pasos


def describir_error_de_api(error: openai.APIError) -> str:
    """Mensaje de una línea para errores de OpenAI (clave inválida, sin red, modelo inexistente)."""
    if isinstance(error, openai.AuthenticationError):
        return "OpenAI rechazó la API key: revisa OPENAI_API_KEY en .env."
    if isinstance(error, openai.NotFoundError):
        return "OpenAI no encontró el modelo: revisa LLM_MODEL y EMBEDDINGS_MODEL en .env."
    if isinstance(error, openai.APIConnectionError):
        return "No se pudo conectar con OpenAI: revisa la conexión a internet."
    if isinstance(error, openai.RateLimitError):
        return "OpenAI rechazó la solicitud por límite de uso o saldo: revisa tu cuenta."
    return f"Error de la API de OpenAI: {error}"


def abrir_base(settings: Settings) -> BaseConocimiento:
    return BaseConocimiento.abrir(settings.vectorstore_dir, crear_embeddings(settings), settings.embeddings_model)


@asynccontextmanager
async def abrir_orquestador(settings: Settings) -> AsyncIterator[Grafo]:
    """Grafo listo para usar con el modelo y la base vectorial reales."""
    base = await asyncio.to_thread(abrir_base, settings)
    yield construir_grafo(crear_llm(settings), base, settings)


async def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Orquestador multi-agente de análisis e investigación (LangGraph).")
    parser.add_argument("consulta", nargs="?", help="Consulta para el equipo de agentes.")
    parser.add_argument("--grafo", action="store_true", help="Imprime el diagrama Mermaid del grafo y termina.")
    args = parser.parse_args(argv)
    if not args.grafo and not (args.consulta or "").strip():
        parser.error("escribe una consulta (o usa --grafo)")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for ruidoso in ("httpx", "httpx2", "chromadb", "openai"):
        logging.getLogger(ruidoso).setLevel(logging.WARNING)
    try:
        settings = Settings.from_env()
        async with abrir_orquestador(settings) as grafo:
            if args.grafo:
                print(grafo.get_graph().draw_mermaid())
                return 0
            ejecucion = await ejecutar(grafo, args.consulta, limite_de_pasos(settings))
            print(formatear_traza(ejecucion))
            return 0
    except (ConfiguracionInvalidaError, FaltaVariableError, SinDocumentosError) as exc:
        print(exc, file=sys.stderr)
        return 1
    except openai.APIError as exc:
        print(describir_error_de_api(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(_main()))
    except KeyboardInterrupt:  # asyncio.run lo relanza fuera de _main
        sys.exit(130)
