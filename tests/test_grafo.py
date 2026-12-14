"""Flujo completo del grafo con un modelo guionado por rol (sin red ni API key)."""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from base_conocimiento import BaseConocimiento
from config import Settings
from state import EstadoOrquestador
from graph import construir_grafo, ejecutar, formatear_traza, limite_de_pasos
from tests.fakes import ModeloPorRol, decide, llamada, pide

CONSULTA = "Un cliente Pyme tuvo 130 minutos de caída en un mes de 30 días. ¿Qué crédito le corresponde?"
INSTR_INV = "Busca el compromiso de disponibilidad del plan Pyme y la tabla de créditos del SLA."
INSTR_ANA = "Calcula la disponibilidad con 130 minutos de caída en 30 días y ubica el crédito en la tabla."
HALLAZGO = "- Pyme: 99,9 % [05_sla_clientes.pdf#p2]\n- Desde 99,0 % hasta el compromiso: 10 % [05_sla_clientes.pdf#p3]"
TRAMOS = [
    {"etiqueta": "crédito 10 %", "desde": 99.0, "hasta": 99.9},
    {"etiqueta": "crédito 25 %", "desde": 95.0, "hasta": 99.0},
    {"etiqueta": "crédito 50 %", "hasta": 95.0},
]
RESPUESTA_OK = "Disponibilidad 99,70 %: le corresponde un crédito del 10 % [05_sla_clientes.pdf#p3]."


def modelo_flujo_feliz() -> ModeloPorRol:
    return ModeloPorRol(
        decisiones=[decide("investigador", INSTR_INV), decide("analista", INSTR_ANA), decide("finalizar")],
        guiones={
            "investigador": [
                pide(llamada("buscar_documentos", "b1", consulta="crédito sobre la factura mensual según la disponibilidad mensual alcanzada")),
                AIMessage(HALLAZGO),
            ],
            "analista": [
                pide(llamada("calcular", "c1", expresion="(43200 - 130) / 43200 * 100")),
                pide(llamada("ubicar_en_tramo", "t1", valor=99.699074, tramos=TRAMOS)),
                AIMessage("- Disponibilidad: 99.699074 %\n- Tramo: crédito 10 %"),
            ],
            "sintetizador": [AIMessage(RESPUESTA_OK)],
        },
    )


async def test_flujo_supervisor_investigador_analista_sintesis(base: BaseConocimiento, settings: Settings) -> None:
    modelo = modelo_flujo_feliz()
    grafo = construir_grafo(modelo, base, settings)
    ejecucion = await ejecutar(grafo, CONSULTA, limite_de_pasos(settings))

    assert ejecucion.ruta == [
        "supervisor", "investigador", "supervisor", "analista", "supervisor", "sintetizador", "validacion",
    ]
    assert [a["agente"] for a in ejecucion.aportes] == ["investigador", "analista"]
    assert [a["numero"] for a in ejecucion.aportes] == [1, 2]
    assert ejecucion.herramientas("investigador") == ["buscar_documentos"]
    assert ejecucion.herramientas("analista") == ["calcular", "ubicar_en_tramo"]
    assert "05_sla_clientes.pdf#p3" in ejecucion.aportes[0]["fuentes"]
    assert json.loads(ejecucion.aportes[1]["llamadas"][1]["resultado"])["tramo"] == "crédito 10 %"
    assert ejecucion.validada and ejecucion.respuesta == RESPUESTA_OK
    assert ejecucion.citas == ["05_sla_clientes.pdf#p3"]
    assert [d["siguiente"] for d in ejecucion.decisiones] == ["investigador", "analista", "sintetizador"]
    assert "supervisor → analista" in formatear_traza(ejecucion)


async def test_estado_final_registra_quien_aporto_que(base: BaseConocimiento, settings: Settings) -> None:
    grafo = construir_grafo(modelo_flujo_feliz(), base, settings)
    estado = await grafo.ainvoke(
        EstadoOrquestador(messages=[HumanMessage(CONSULTA)], consulta=CONSULTA, delegaciones=0, tarea_completada=False),
        {"recursion_limit": limite_de_pasos(settings)},
    )
    assert estado["tarea_completada"] is True
    assert estado["delegaciones"] == 2
    assert [m.type for m in estado["messages"]] == ["human", "ai"]  # solo la conversación con el usuario
    assert estado["messages"][-1].content == RESPUESTA_OK
    assert {a["agente"]: a["instruccion"] for a in estado["aportes"]} == {"investigador": INSTR_INV, "analista": INSTR_ANA}


async def test_especialistas_reciben_solo_su_instruccion_y_contexto(base: BaseConocimiento, settings: Settings) -> None:
    """Contaminación de contexto: ni el investigador ni el analista ven la consulta ni las decisiones del supervisor."""
    modelo = modelo_flujo_feliz()
    await ejecutar(construir_grafo(modelo, base, settings), CONSULTA, limite_de_pasos(settings))

    primera_inv = modelo.recibidos["investigador"][0]
    assert [type(m) for m in primera_inv] == [SystemMessage, HumanMessage]
    assert primera_inv[1].content == INSTR_INV

    primera_ana = modelo.recibidos["analista"][0]
    entrada_ana = str(primera_ana[1].content)
    assert len(primera_ana) == 2 and INSTR_ANA in entrada_ana and HALLAZGO in entrada_ana
    assert CONSULTA not in entrada_ana and "guion" not in entrada_ana  # ni la consulta ni las razones del supervisor
    assert "buscar_documentos" not in entrada_ana  # ni los resultados crudos de las herramientas del investigador

    entrada_sup = str(modelo.recibidos["supervisor"][1][1].content)
    assert CONSULTA in entrada_sup and HALLAZGO in entrada_sup and "Delegaciones usadas: 1 de" in entrada_sup


async def test_error_de_herramienta_vuelve_al_especialista(base: BaseConocimiento, settings: Settings) -> None:
    modelo = ModeloPorRol(
        decisiones=[decide("analista", "Calcula 1 - 0,5"), decide("finalizar")],
        guiones={
            "analista": [
                pide(llamada("calcular", "c1", expresion="1 - 0,5")),
                pide(llamada("calcular", "c2", expresion="1 - 0.5")),
                AIMessage("Resultado: 0.5"),
            ],
            "sintetizador": [AIMessage("El resultado es 0,5.")],
        },
    )
    ejecucion = await ejecutar(construir_grafo(modelo, base, settings), "¿Cuánto es 1 - 0,5?", limite_de_pasos(settings))
    llamadas = ejecucion.aportes[0]["llamadas"]
    assert [c["error"] for c in llamadas] == [True, False]
    assert "punto como separador decimal" in llamadas[0]["resultado"]
    tool_msgs = [m for m in modelo.recibidos["analista"][1] if isinstance(m, ToolMessage)]
    assert tool_msgs[0].status == "error"  # el modelo vio el error y pudo corregir
    assert ejecucion.validada


async def test_regla_de_parada_corta_al_supervisor_infinito(base: BaseConocimiento) -> None:
    settings = Settings(max_delegaciones=3)
    modelo = ModeloPorRol(
        por_defecto={
            "supervisor": lambda: decide("investigador", "Busca otra vez el SLA."),
            "investigador": lambda: AIMessage("No está en los documentos."),
            "sintetizador": lambda: AIMessage("No encontré el dato en los documentos."),
        }
    )
    ejecucion = await ejecutar(construir_grafo(modelo, base, settings), "¿Cuánto cuesta el plan Pyme?", limite_de_pasos(settings))
    assert ejecucion.ruta.count("investigador") == 3
    assert [d["forzada"] for d in ejecucion.decisiones] == [False, False, False, True]
    assert ejecucion.decisiones[-1]["siguiente"] == "sintetizador"
    assert len(modelo.recibidos["supervisor"]) == 3  # la cuarta decisión no consultó al LLM
    assert ejecucion.validada


async def test_validacion_rechazada_vuelve_a_redactar(base: BaseConocimiento, settings: Settings) -> None:
    modelo = modelo_flujo_feliz()
    modelo.guiones["sintetizador"] = [AIMessage("Le corresponde un crédito del 15 % [05_sla_clientes.pdf#p3]."), AIMessage(RESPUESTA_OK)]
    ejecucion = await ejecutar(construir_grafo(modelo, base, settings), CONSULTA, limite_de_pasos(settings))

    assert ejecucion.ruta[-5:] == ["supervisor", "sintetizador", "validacion", "sintetizador", "validacion"]
    assert [v["aprobada"] for v in ejecucion.validaciones] == [False, True]
    assert "15" in ejecucion.validaciones[0]["problemas"][0]
    assert "15 %" in ejecucion.validaciones[0]["respuesta"]  # el borrador rechazado queda guardado
    assert "borrador rechazado" in formatear_traza(ejecucion)
    assert len(modelo.recibidos["supervisor"]) == 3  # el rechazo no vuelve a consultar al supervisor
    assert "rechazada por la validación" in str(modelo.recibidos["sintetizador"][-1][1].content)
    assert ejecucion.respuesta == RESPUESTA_OK


async def test_sin_intentos_entrega_la_respuesta_con_aviso(base: BaseConocimiento) -> None:
    settings = Settings(max_intentos_sintesis=1)
    modelo = ModeloPorRol(
        decisiones=[decide("finalizar")],
        guiones={"sintetizador": [AIMessage("Son 42 documentos [inventado.md#L1-2].")]},
    )
    ejecucion = await ejecutar(construir_grafo(modelo, base, settings), "Hola", limite_de_pasos(settings))
    assert ejecucion.ruta == ["supervisor", "sintetizador", "validacion"]
    assert not ejecucion.validada
    assert "⚠ Validación automática no superada" in ejecucion.respuesta
    assert "inventado.md#L1-2" in ejecucion.respuesta and "42" in ejecucion.respuesta


async def test_especialista_que_agota_sus_pasos_queda_incompleto(base: BaseConocimiento) -> None:
    settings = Settings(especialista_max_pasos=3)
    modelo = ModeloPorRol(
        decisiones=[decide("investigador", "Busca el SLA."), decide("finalizar")],
        guiones={"sintetizador": [AIMessage("No pude completar la búsqueda.")]},
        por_defecto={"investigador": lambda: pide(llamada("buscar_documentos", "b", consulta="SLA"))},
    )
    ejecucion = await ejecutar(construir_grafo(modelo, base, settings), "¿Qué dice el SLA?", limite_de_pasos(settings))
    aporte = ejecucion.aportes[0]
    assert not aporte["completo"] and "agotó sus 3 pasos" in aporte["contenido"]
    assert aporte["llamadas"] and aporte["fuentes"]  # se conserva lo que alcanzó a consultar
    assert "[INCOMPLETO]" in str(modelo.recibidos["supervisor"][1][1].content)


async def test_supervisor_sin_instruccion_delega_la_consulta(base: BaseConocimiento, settings: Settings) -> None:
    modelo = ModeloPorRol(
        decisiones=[decide("investigador", "  "), decide("finalizar")],
        guiones={"investigador": [AIMessage("Nada.")], "sintetizador": [AIMessage("Nada.")]},
    )
    ejecucion = await ejecutar(construir_grafo(modelo, base, settings), "¿Qué es Nimbus?", limite_de_pasos(settings))
    assert ejecucion.decisiones[0]["instruccion"] == "¿Qué es Nimbus?"


def test_aristas_condicionales_del_supervisor(base: BaseConocimiento, settings: Settings) -> None:
    dibujo = construir_grafo(ModeloPorRol(), base, settings).get_graph()
    aristas = {(e.source, e.target, e.conditional) for e in dibujo.edges}
    for especialista in ("investigador", "analista", "sintetizador"):
        assert ("supervisor", especialista, True) in aristas
    assert ("investigador", "supervisor", False) in aristas
    assert ("analista", "supervisor", False) in aristas
    assert ("validacion", "__end__", True) in aristas and ("validacion", "sintetizador", True) in aristas


def test_limite_de_pasos_cubre_el_peor_camino() -> None:
    s = Settings(max_delegaciones=5, max_intentos_sintesis=2)
    # 5 delegaciones (2 pasos c/u) + la decisión de finalizar + 2 síntesis (2 pasos c/u) = 15 pasos.
    assert limite_de_pasos(s) >= 15


async def test_peor_camino_termina_dentro_del_limite(base: BaseConocimiento) -> None:
    """Supervisor que nunca finaliza y síntesis siempre rechazada: las dos reglas de parada cortan sin GraphRecursionError."""
    settings = Settings(max_delegaciones=4, max_intentos_sintesis=3)
    modelo = ModeloPorRol(
        por_defecto={
            "supervisor": lambda: decide("analista", "Calcula otra vez."),
            "analista": lambda: AIMessage("Listo."),
            "sintetizador": lambda: AIMessage("Son 777 unidades."),
        }
    )
    ejecucion = await ejecutar(construir_grafo(modelo, base, settings), "¿Cuánto es?", limite_de_pasos(settings))
    assert len(ejecucion.ruta) == 2 * 4 + 1 + 2 * 3
    assert [v["aprobada"] for v in ejecucion.validaciones] == [False, False, False]
    assert "⚠ Validación automática no superada" in ejecucion.respuesta


def test_readme_tiene_el_diagrama_del_grafo(base: BaseConocimiento, settings: Settings) -> None:
    readme = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
    mermaid = construir_grafo(ModeloPorRol(), base, settings).get_graph().draw_mermaid()
    cuerpo = mermaid.split("---\n", 2)[2].strip()  # sin el bloque de configuración inicial
    assert f"```mermaid\n{cuerpo}\n```" in readme


async def test_refinar_le_pasa_al_especialista_su_aporte_anterior(base: BaseConocimiento, settings: Settings) -> None:
    modelo = ModeloPorRol(
        decisiones=[decide("analista", "Calcula 2 + 2."), decide("analista", "Revisa tu cálculo."), decide("finalizar")],
        guiones={
            "analista": [AIMessage("Resultado: 5"), AIMessage("Corregido: 4")],
            "sintetizador": [AIMessage("Listo.")],
        },
    )
    await ejecutar(construir_grafo(modelo, base, settings), "¿2 + 2?", limite_de_pasos(settings))
    primera, segunda = (str(r[1].content) for r in modelo.recibidos["analista"])
    assert "Tu aporte anterior" not in primera
    assert "Tu aporte anterior" in segunda and "Resultado: 5" in segunda
