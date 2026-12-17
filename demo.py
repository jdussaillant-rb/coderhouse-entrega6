"""Demo con el modelo real: escenarios que obligan a delegar y verificaciones automáticas sobre la traza.

Cada escenario declara qué muestra y qué debe cumplir su ejecución. Las
verificaciones revisan datos (cifras calculadas, fuentes citadas, herramientas
usadas, orden de las delegaciones, validación final), no la redacción del modelo.

Uso::

    python demo.py                 # todos los escenarios -> trazas/traza_demo.log y .json
    python demo.py --solo pyme_credito
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import openai

from base_conocimiento import SinDocumentosError
from config import ConfiguracionInvalidaError, FaltaVariableError, Settings
from graph import Ejecucion, Grafo, ejecutar, formatear_traza, limite_de_pasos
from main import abrir_orquestador, describir_error_de_api
from validation import interpretaciones, numeros_en

DIR_TRAZAS = Path(__file__).resolve().parent / "trazas"


@dataclass(frozen=True)
class Escenario:
    nombre: str
    muestra: str
    consulta: str
    cifras: tuple[float, ...] = ()  # deben aparecer en la respuesta (±0,01)
    porcentajes: tuple[float, ...] = ()  # deben aparecer seguidas de "%" (±0,01)
    citas: tuple[str, ...] = ()  # deben estar entre las citas de la respuesta
    textos: tuple[str, ...] = ()  # identificadores que deben aparecer (códigos, etc.)
    herramientas_analista: tuple[str, ...] = ()  # el analista debe usar al menos estas
    necesita_analista: bool = True
    tolerancia: float = 0.01
    grupo: str = "desarrollo"  # "desarrollo": se usó para ajustar los prompts; "control": nunca


ESCENARIOS: tuple[Escenario, ...] = (
    Escenario(
        "pyme_credito",
        "flujo base: investigador -> analista -> síntesis (el ejemplo del enunciado)",
        "Un cliente del plan Pyme tuvo 2 h 10 min de caída no programada en noviembre (30 días). "
        "¿Qué disponibilidad tuvo y qué crédito le corresponde según el SLA?",
        porcentajes=(99.70, 10),
        citas=("05_sla_clientes.pdf#p3",),
        herramientas_analista=("calcular",),
    ),
    Escenario(
        "corporativo_tramo_25",
        "otro plan y otro tramo de la tabla",
        "Un cliente Corporativo tuvo 9 horas de indisponibilidad en un mes de 30 días. "
        "¿Qué disponibilidad alcanzó y qué porcentaje de crédito recibe?",
        porcentajes=(98.75, 25),
        citas=("05_sla_clientes.pdf#p3",),
        herramientas_analista=("calcular",),
    ),
    Escenario(
        "emprende_tope",
        "excepción del documento: el plan Emprende tiene un tope de crédito",
        "Un cliente del plan Emprende tuvo 40 horas de caída en un mes de 31 días. ¿Qué crédito le corresponde?",
        porcentajes=(94.62, 10),
        citas=("05_sla_clientes.pdf#p3",),
        herramientas_analista=("calcular",),
    ),
    Escenario(
        "mantenimiento_excluido",
        "condición del documento: el mantenimiento programado no cuenta como caída",
        "En un mes de 30 días, un cliente Pyme tuvo 3 horas de mantenimiento programado avisado con 10 días de "
        "anticipación y 35 minutos de caída no programada. ¿Cuál fue su disponibilidad según el SLA y le corresponde crédito?",
        porcentajes=(99.92,),
        citas=("05_sla_clientes.pdf#p3",),
        herramientas_analista=("calcular",),
    ),
    Escenario(
        "excedente_pyme",
        "otro documento (cuotas por plan) y un cálculo de cobro",
        "Un cliente del plan Pyme emitió 13.400 documentos este mes. ¿Cuántos documentos exceden su cuota y cuánto se le cobra por el excedente?",
        cifras=(3400, 68),
        citas=("01_arquitectura_plataforma.md#L53-61",),
        herramientas_analista=("calcular",),
    ),
    Escenario(
        "rate_limit",
        "tres fuentes: cuotas, catálogo de errores y un cálculo de tasa",
        "Un cliente Pyme envía 1.500 solicitudes por minuto a la API, repartidas de forma pareja. "
        "¿Supera su rate limit? Si lo supera, ¿qué código de error de Nimbus recibe y qué debe hacer?",
        cifras=(25, 20),
        textos=("NMB-4291",),
        herramientas_analista=("calcular",),
    ),
    Escenario(
        "dato_inexistente",
        "falta un dato en los documentos: no se inventa",
        "Un cliente Pyme tuvo 99,2 % de disponibilidad en marzo. ¿Cuántos dólares de crédito recibe?",
        porcentajes=(10,),
        citas=("05_sla_clientes.pdf#p3",),
        necesita_analista=False,
    ),
    Escenario(
        "soporte_horas_habiles",
        "reglas de horario hábil: plazo de primera respuesta",
        "Un cliente Pyme abrió un caso SEV2 el viernes a las 16:00. ¿Hasta qué día y hora tiene Nimbus para darle "
        "la primera respuesta según el SLA?",
        cifras=(11,),
        textos=("lunes",),
        citas=("05_sla_clientes.pdf#p4",),
        necesita_analista=False,
    ),
    # --- Control: escritos antes de ajustar los prompts y nunca usados para ajustarlos. ---
    Escenario(
        "c_corporativo_cumple",
        "control: caída chica que no baja del compromiso",
        "Un cliente Corporativo tuvo 15 minutos de caída en un mes de 31 días. ¿Qué disponibilidad tuvo y le corresponde crédito?",
        porcentajes=(99.97,),
        citas=("05_sla_clientes.pdf#p2",),
        herramientas_analista=("calcular",),
        grupo="control",
    ),
    Escenario(
        "c_pyme_tramo_50",
        "control: tramo más bajo de la tabla",
        "Un cliente Pyme tuvo 50 horas de caída no programada en un mes de 30 días. ¿Qué disponibilidad alcanzó y qué crédito recibe?",
        porcentajes=(93.06, 50),
        citas=("05_sla_clientes.pdf#p3",),
        herramientas_analista=("calcular",),
        grupo="control",
    ),
    Escenario(
        "c_excedente_emprende",
        "control: excedente en otro plan",
        "Un cliente Emprende emitió 1.250 documentos en el mes. ¿Cuántos exceden su cuota y cuánto paga por ellos?",
        cifras=(750, 15),
        citas=("01_arquitectura_plataforma.md#L53-61",),
        herramientas_analista=("calcular",),
        grupo="control",
    ),
    Escenario(
        "c_rate_corporativo",
        "control: tasa por segundo con decimales y código de error",
        "Un cliente Corporativo envía 7.000 solicitudes por minuto de forma pareja. ¿Cuántas solicitudes por segundo son, "
        "supera su rate limit y qué código de error de Nimbus recibiría?",
        cifras=(116.67, 100),
        textos=("NMB-4291",),
        herramientas_analista=("calcular",),
        grupo="control",
    ),
    Escenario(
        "c_mantenimiento_emergencia",
        "control: el mantenimiento de emergencia sí cuenta como caída",
        "En un mes de 30 días, un cliente Pyme tuvo 2 horas de mantenimiento de emergencia para corregir una "
        "vulnerabilidad crítica y ninguna otra caída. ¿Qué disponibilidad tuvo según el SLA y qué crédito le corresponde?",
        porcentajes=(99.72, 10),
        citas=("05_sla_clientes.pdf#p3",),
        herramientas_analista=("calcular",),
        grupo="control",
    ),
    Escenario(
        "c_webhooks",
        "control: límites de webhooks y código de error",
        "Un cliente Pyme quiere registrar 5 endpoints de webhooks. ¿Cuántos endpoints más de los permitidos por su "
        "plan está pidiendo? Y si fuera del plan Emprende, ¿qué código de error recibiría?",
        cifras=(2, 3),
        textos=("NMB-4030",),
        herramientas_analista=("calcular",),
        grupo="control",
    ),
    Escenario(
        "c_retencion",
        "control: plazos de almacenamiento y un porcentaje",
        "¿Cuántos días pasan los PDF en la clase de almacenamiento estándar de S3 antes de moverse a Glacier, y qué "
        "porcentaje del plazo total de conservación (en días, años de 365) representa ese período?",
        cifras=(90,),
        porcentajes=(3.52,),
        citas=("01_arquitectura_plataforma.md#L34-39",),
        herramientas_analista=("calcular",),
        grupo="control",
    ),
    Escenario(
        "c_exclusion_sii",
        "control: exclusión del SLA (caída de la autoridad tributaria)",
        "En un mes de 30 días, un cliente Corporativo tuvo 2 horas sin poder emitir porque el SII estuvo caído, y "
        "aparte 10 minutos de errores 5xx en la API de Nimbus. ¿Qué disponibilidad cuenta para el SLA y le corresponde crédito?",
        porcentajes=(99.98,),
        citas=("05_sla_clientes.pdf#p4",),
        herramientas_analista=("calcular",),
        grupo="control",
    ),
)


@dataclass
class Resultado:
    escenario: Escenario
    ejecucion: Ejecucion
    verificaciones: list[tuple[str, bool]] = field(default_factory=list)

    @property
    def aprobadas(self) -> int:
        return sum(ok for _, ok in self.verificaciones)


PATRON_PORCENTAJE = re.compile(r"(\d+(?:[.,]\d+)*)\s*%")


def cifra_presente(respuesta: str, esperada: float, tolerancia: float, porcentaje: bool = False) -> bool:
    """``esperada`` aparece en la respuesta; con ``porcentaje``, solo cuenta si va seguida de "%"."""
    tokens = PATRON_PORCENTAJE.findall(respuesta) if porcentaje else numeros_en(respuesta)
    return any(abs(valor - esperada) <= tolerancia for token in tokens for valor, _ in interpretaciones(token))


def verificar(escenario: Escenario, ejecucion: Ejecucion, max_delegaciones: int) -> list[tuple[str, bool]]:
    ruta = ejecucion.ruta
    investigador = ruta.index("investigador") if "investigador" in ruta else None
    checks: list[tuple[str, bool]] = [
        ("sin excepciones", ejecucion.error is None),
        ("delegó primero al investigador", investigador == 1),
        ("el investigador usó sus herramientas", bool(ejecucion.herramientas("investigador"))),
        ("terminó por la síntesis validada", ruta[-2:] == ["sintetizador", "validacion"] and ejecucion.validada),
        ("sin parada forzada (tope, repetición o salida inválida)", not any(d["forzada"] for d in ejecucion.decisiones)),
        (f"a lo más {max_delegaciones} delegaciones", ruta.count("investigador") + ruta.count("analista") <= max_delegaciones),
    ]
    if escenario.necesita_analista:
        analista = ruta.index("analista") if "analista" in ruta else None
        checks.append(
            (
                "el analista intervino después del investigador",
                analista is not None and investigador is not None and analista > investigador,
            )
        )
        usadas = set(ejecucion.herramientas("analista"))
        for herramienta in escenario.herramientas_analista:
            checks.append((f"el analista usó {herramienta}", herramienta in usadas))
    for cifra in escenario.cifras:
        checks.append((f"la respuesta dice {cifra:g}", cifra_presente(ejecucion.respuesta, cifra, escenario.tolerancia)))
    for cifra in escenario.porcentajes:
        presente = cifra_presente(ejecucion.respuesta, cifra, escenario.tolerancia, porcentaje=True)
        checks.append((f"la respuesta dice {cifra:g} %", presente))
    for cita in escenario.citas:
        checks.append((f"cita {cita}", cita in ejecucion.citas))
    for texto in escenario.textos:
        checks.append((f"menciona {texto}", texto.lower() in ejecucion.respuesta.lower()))
    return checks


async def correr_escenario(grafo: Grafo, escenario: Escenario, settings: Settings, limite: asyncio.Semaphore) -> Resultado:
    async with limite:
        try:
            ejecucion = await ejecutar(grafo, escenario.consulta, limite_de_pasos(settings))
        except Exception as exc:  # un escenario que falla no debe tirar la corrida entera
            detalle = describir_error_de_api(exc) if isinstance(exc, openai.APIError) else f"{type(exc).__name__}: {exc}"
            ejecucion = Ejecucion(consulta=escenario.consulta, respuesta=f"(error: {detalle})", error=detalle)
    return Resultado(escenario, ejecucion, verificar(escenario, ejecucion, settings.max_delegaciones))


def informe(resultados: list[Resultado]) -> str:
    bloques = []
    for r in resultados:
        cabecera = f"=== [{r.escenario.nombre}] {r.escenario.muestra} · {r.aprobadas}/{len(r.verificaciones)} verificaciones"
        detalle = "\n".join(f"  [{'ok' if ok else 'FALLA'}] {texto}" for texto, ok in r.verificaciones)
        bloques.append(f"{cabecera}\n{formatear_traza(r.ejecucion)}\n{detalle}")
    total = sum(r.aprobadas for r in resultados)
    posibles = sum(len(r.verificaciones) for r in resultados)
    completos = sum(r.aprobadas == len(r.verificaciones) for r in resultados)
    bloques.append(f"TOTAL: {total}/{posibles} verificaciones · {completos}/{len(resultados)} escenarios completos")
    return "\n\n".join(bloques)


def guardar(resultados: list[Resultado], directorio: Path) -> None:
    directorio.mkdir(exist_ok=True)
    (directorio / "traza_demo.log").write_text(informe(resultados) + "\n", encoding="utf-8")
    datos = [
        {
            "escenario": r.escenario.nombre,
            "verificaciones": [{"verificacion": t, "ok": ok} for t, ok in r.verificaciones],
            "ejecucion": r.ejecucion.model_dump(),
        }
        for r in resultados
    ]
    (directorio / "traza_demo.json").write_text(json.dumps(datos, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


async def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Escenarios del orquestador con el modelo real.")
    parser.add_argument("--solo", choices=[e.nombre for e in ESCENARIOS], help="Corre un solo escenario.")
    parser.add_argument("--grupo", choices=["desarrollo", "control"], help="Corre solo un grupo de escenarios.")
    parser.add_argument("--paralelo", type=int, default=4, choices=range(1, 9), metavar="1-8", help="Escenarios a la vez (default: 4).")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    escenarios = [e for e in ESCENARIOS if args.solo in (None, e.nombre) and args.grupo in (None, e.grupo)]
    if not escenarios:
        parser.error(f"el escenario {args.solo} no pertenece al grupo {args.grupo}")
    try:
        settings = Settings.from_env()
        async with abrir_orquestador(settings) as grafo:
            inicio = time.perf_counter()
            limite = asyncio.Semaphore(args.paralelo)
            resultados = list(await asyncio.gather(*(correr_escenario(grafo, e, settings, limite) for e in escenarios)))
    except (ConfiguracionInvalidaError, FaltaVariableError, SinDocumentosError) as exc:
        print(exc, file=sys.stderr)
        return 1
    except openai.APIError as exc:
        print(describir_error_de_api(exc), file=sys.stderr)
        return 1
    print(informe(resultados))
    print(f"({time.perf_counter() - inicio:.0f} s)")
    if args.solo is None and args.grupo is None:
        guardar(resultados, DIR_TRAZAS)
    return 0 if all(r.aprobadas == len(r.verificaciones) for r in resultados) else 2


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(_main()))
    except KeyboardInterrupt:
        sys.exit(130)
