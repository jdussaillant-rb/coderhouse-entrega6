from __future__ import annotations

from pathlib import Path

import httpx2
import openai
import pytest
from langchain_core.messages import AIMessage

import main
from base_conocimiento import BaseConocimiento
from config import Settings
from main import describir_error_de_api
from tests.fakes import ModeloPorRol, decide

_PETICION = httpx2.Request("POST", "https://api.openai.com/v1/chat/completions")


def _error(clase: type[openai.APIStatusError], codigo: int) -> openai.APIStatusError:
    return clase("x", response=httpx2.Response(codigo, request=_PETICION), body=None)


@pytest.fixture(autouse=True)
def entorno(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, base: BaseConocimiento) -> None:
    monkeypatch.setenv("VECTORSTORE_DIR", str(tmp_path / "vs"))
    monkeypatch.setattr(main, "abrir_base", lambda settings: base)


async def test_consulta_imprime_la_traza(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    modelo = ModeloPorRol(decisiones=[decide("finalizar")], guiones={"sintetizador": [AIMessage("Hola.")]})
    monkeypatch.setattr(main, "crear_llm", lambda settings: modelo)
    assert await main._main(["Hola"]) == 0
    salida = capsys.readouterr().out
    assert 'Consulta: "Hola"' in salida and "validación (intento 1): aprobada" in salida
    assert "Ruta: supervisor → sintetizador → validacion" in salida


async def test_grafo_imprime_mermaid(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(main, "crear_llm", lambda settings: ModeloPorRol())
    assert await main._main(["--grafo"]) == 0
    assert capsys.readouterr().out.startswith("---\nconfig:")


async def test_consulta_vacia_se_rechaza() -> None:
    with pytest.raises(SystemExit) as salida:
        await main._main(["   "])
    assert salida.value.code == 2


async def test_sin_api_key_falla_sin_traceback(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr("config.load_dotenv", lambda: None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert await main._main(["Hola"]) == 1
    assert "Falta OPENAI_API_KEY" in capsys.readouterr().err


async def test_error_de_api_sin_traceback(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    def falla(settings: Settings) -> BaseConocimiento:
        raise _error(openai.AuthenticationError, 401)

    monkeypatch.setattr(main, "abrir_base", falla)
    assert await main._main(["Hola"]) == 1
    error = capsys.readouterr().err
    assert "rechazó la API key" in error and "Traceback" not in error


@pytest.mark.parametrize(
    ("error", "mensaje"),
    [
        (_error(openai.NotFoundError, 404), "no encontró el modelo"),
        (_error(openai.RateLimitError, 429), "límite de uso"),
        (openai.APIConnectionError(request=_PETICION), "conexión a internet"),
        (_error(openai.InternalServerError, 500), "Error de la API"),
    ],
)
def test_describir_error_de_api(error: openai.APIError, mensaje: str) -> None:
    assert mensaje in describir_error_de_api(error)
