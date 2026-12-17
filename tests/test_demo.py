from __future__ import annotations

from demo import ESCENARIOS, Escenario, cifra_presente, verificar
from graph import Ejecucion
from state import Aporte, Decision, LlamadaHerramienta, Validacion


def test_cifra_presente_en_ambos_formatos() -> None:
    assert cifra_presente("Disponibilidad de 99,70 % y 43.200 minutos", 99.70, 0.01)
    assert cifra_presente("Excedente: 3,400 documentos", 3400, 0.01)
    assert not cifra_presente("Disponibilidad de 99,5 %", 99.70, 0.01)


def test_porcentaje_exige_el_signo() -> None:
    respuesta = "2 horas y 10 minutos; no le corresponde crédito (99,70 %)."
    assert cifra_presente(respuesta, 10, 0.01) and not cifra_presente(respuesta, 10, 0.01, porcentaje=True)
    assert cifra_presente(respuesta, 99.70, 0.01, porcentaje=True)
    assert cifra_presente("crédito del 10%", 10, 0.01, porcentaje=True)


def test_escenarios_con_nombre_unico_y_grupos_parejos() -> None:
    nombres = [e.nombre for e in ESCENARIOS]
    assert len(nombres) == len(set(nombres))
    assert sum(e.grupo == "control" for e in ESCENARIOS) == sum(e.grupo == "desarrollo" for e in ESCENARIOS) == 8


def _ejecucion(ruta: list[str], respuesta: str, forzada: bool = False) -> Ejecucion:
    llamada = LlamadaHerramienta(herramienta="calcular", argumentos={}, resultado="{}", error=False)
    busqueda = LlamadaHerramienta(herramienta="buscar_documentos", argumentos={}, resultado="[]", error=False)
    return Ejecucion(
        consulta="c",
        respuesta=respuesta,
        ruta=ruta,
        decisiones=[Decision(numero=1, siguiente="sintetizador", instruccion="", razon="", forzada=forzada)],
        aportes=[
            Aporte(agente="investigador", numero=1, instruccion="", contenido="", llamadas=[busqueda], fuentes=[], completo=True),
            Aporte(agente="analista", numero=2, instruccion="", contenido="", llamadas=[llamada], fuentes=[], completo=True),
        ],
        validaciones=[Validacion(intento=1, aprobada=True, problemas=[], respuesta=respuesta)],
        citas=["a.pdf#p1"],
    )


ESCENARIO = Escenario("x", "m", "c", cifras=(68,), citas=("a.pdf#p1",), textos=("NMB-4291",), herramientas_analista=("calcular",))
RUTA_OK = ["supervisor", "investigador", "supervisor", "analista", "supervisor", "sintetizador", "validacion"]


def test_verificar_todo_ok() -> None:
    checks = verificar(ESCENARIO, _ejecucion(RUTA_OK, "Paga 68 USD por NMB-4291 [a.pdf#p1]."), max_delegaciones=5)
    assert all(ok for _, ok in checks) and len(checks) == 11


def test_verificar_detecta_fallas() -> None:
    ruta = ["supervisor", "analista", "supervisor", "investigador", "supervisor", "sintetizador", "validacion"]
    checks = dict(verificar(ESCENARIO, _ejecucion(ruta, "Paga 70 USD.", forzada=True), max_delegaciones=5))
    assert not checks["delegó primero al investigador"]
    assert not checks["el analista intervino después del investigador"]
    assert not checks["sin parada forzada (tope, repetición o salida inválida)"]
    assert not checks["la respuesta dice 68"] and not checks["menciona NMB-4291"]


def test_verificar_sin_investigador_no_lanza() -> None:
    ejecucion = _ejecucion(["supervisor", "sintetizador", "validacion"], "")
    checks = dict(verificar(ESCENARIO, ejecucion, max_delegaciones=5))
    assert not checks["delegó primero al investigador"]
    assert not checks["el analista intervino después del investigador"]


def test_verificar_marca_la_excepcion() -> None:
    ejecucion = Ejecucion(consulta="c", respuesta="(error: x)", error="RuntimeError: x")
    assert not dict(verificar(ESCENARIO, ejecucion, max_delegaciones=5))["sin excepciones"]
