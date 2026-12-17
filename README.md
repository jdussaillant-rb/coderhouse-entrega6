# Pre-entrega 6: Orquestador multi-agente de análisis e investigación

Un **supervisor** hecho con LangGraph recibe una consulta y decide, paso a paso, a quién delegarla: un **investigador** que busca en una base vectorial ChromaDB y un **analista** que calcula con herramientas. Cuando la rúbrica del supervisor se cumple, una fase de **síntesis** redacta la respuesta y un nodo de **validación** (determinista, sin LLM) la revisa antes del `END`. Los documentos son los manuales de *Nimbus Cloud*, una empresa **ficticia** que ya usé en las pre-entregas 3 y 4 ([`data/`](data): SLA en PDF, cuotas por plan, códigos de error, runbooks). El supervisor, los especialistas y la síntesis usan `gpt-4o-mini` con `temperature=0`.

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	supervisor(supervisor)
	investigador(investigador)
	analista(analista)
	sintetizador(sintetizador)
	validacion(validacion)
	__end__([<p>__end__</p>]):::last
	__start__ --> supervisor;
	analista --> supervisor;
	investigador --> supervisor;
	sintetizador --> validacion;
	supervisor -.-> analista;
	supervisor -.-> investigador;
	supervisor -.-> sintetizador;
	validacion -.-> __end__;
	validacion -.-> sintetizador;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

El diagrama sale tal cual de `grafo.get_graph().draw_mermaid()` (`python main.py --grafo`, que necesita el `.env`) y un test verifica que coincida con el grafo. Las flechas punteadas son aristas condicionales: sus funciones devuelven un `Literal` con el nombre del nodo siguiente.

## Cómo correrlo

Requisitos: Python 3.12 y una API key de OpenAI. `requirements.txt` trae lo necesario para ejecutar; `requirements-dev.txt` lo incluye y suma lo de testeo (`pytest`, `mypy`) y lo necesario para el notebook.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env      # completar OPENAI_API_KEY; el resto tiene defaults válidos
python main.py "Un cliente Pyme emitió 13.400 documentos este mes. ¿Cuánto paga de excedente?"
python demo.py            # 16 escenarios con verificaciones -> trazas/traza_demo.log y .json
pytest -q && mypy         # 92 tests sin red ni API key · tipado strict
```

La primera ejecución indexa los 46 fragmentos en `vectorstore/` (unos segundos); después solo se reindexa si cambian los documentos o el modelo de embeddings. [`demo.ipynb`](demo.ipynb) muestra una consulta real nodo por nodo, con su salida guardada.

## Qué hace cada parte

| Archivo | Qué hace |
|---|---|
| [`state.py`](state.py) | `EstadoOrquestador(MessagesState)`. `messages` guarda solo la conversación con el usuario. `aportes`, `decisiones` y `validaciones` se acumulan con `operator.add`: queda registrado qué agente aportó qué (instrucción, respuesta, herramientas, resultados, fuentes) y cada borrador revisado. Suma `siguiente_agente`, `delegaciones` y `tarea_completada`. |
| [`agents/supervisor.py`](agents/supervisor.py) | Decide con salida estructurada (`investigador`, `analista` o `finalizar`) y le escribe una instrucción al especialista. Su prompt tiene la rúbrica que revisa antes de finalizar. |
| [`agents/research_agent.py`](agents/research_agent.py) | Agente ReAct con `buscar_documentos` (búsqueda semántica en Chroma) y `buscar_codigo_error` (búsqueda exacta). No calcula. |
| [`agents/analyst_agent.py`](agents/analyst_agent.py) | Agente ReAct con `calcular` (aritmética segura recorriendo el AST, sin `eval`) y `ubicar_en_tramo` (en qué fila de una tabla cae un valor). No consulta documentos. |
| [`agents/synthesizer.py`](agents/synthesizer.py) · [`validation.py`](validation.py) | Redacción final y sus chequeos: cada cita `[archivo#ubicación]` debe ser un fragmento recuperado, no se aceptan corchetes que no sean citas (`[Aporte 2]`, `[cálculo]`) y cada cifra debe salir de la consulta, de un documento o de una herramienta del analista. |
| [`graph.py`](graph.py) · [`main.py`](main.py) | `StateGraph` con `add_node` y `add_conditional_edges`, la traza legible y la CLI (errores de OpenAI en una línea, sin traceback). |
| [`base_conocimiento.py`](base_conocimiento.py) | Fragmentos con ID citable (`05_sla_clientes.pdf#p3`, `01_arquitectura_plataforma.md#L53-61`, `06_codigos_error_api.json#NMB-4291`) e índice Chroma persistente. |

Las herramientas son de los especialistas; el supervisor y la síntesis no usan. Los especialistas se crean con `create_agent` de `langchain.agents`, que en LangGraph 1.x reemplaza a `langgraph.prebuilt.create_react_agent` (quedó deprecado).

## Por qué esta topología y cómo se resuelven los conflictos

- **Supervisor jerárquico** en vez de una cadena fija: la cantidad y el orden de las delegaciones dependen de la consulta (un dato faltante se pide de nuevo, un cálculo mal hecho se manda a refinar), y todo pasa por un único punto que decide y deja registrado por qué.
- **Contexto acotado:** el investigador recibe solo la instrucción del supervisor. El analista recibe la instrucción y las respuestas del investigador, sin la consulta original ni los resultados crudos de las búsquedas. Si el supervisor pide refinar, el especialista recibe además su propio aporte anterior. El supervisor ve las respuestas de cada aporte, pero no los resultados crudos de las herramientas. La excepción es un aporte incompleto: trae un extracto de lo que el especialista alcanzó a obtener, para que el reintento siga desde ahí. Un test verifica qué mensajes recibe cada uno.
- **Conflictos:** sobre lo que dice un documento manda el investigador, con su fuente; sobre los cálculos y qué regla o tramo aplica manda el analista, porque los hizo con herramientas; las conclusiones del investigador sobre el caso se ignoran. La regla salió de la primera prueba: el investigador concluyó por su cuenta "crédito del 50 %", el supervisor le creyó por sobre el cálculo correcto del analista (10 %) y lo hizo recalcular cuatro veces. Ojo: la regla vive en los prompts del supervisor y de la síntesis, el código no la impone.
- **Paradas:** al llegar a `ORQ_MAX_DELEGACIONES` (5) el supervisor pasa a la síntesis sin consultar al LLM. Si repite una instrucción que el especialista acaba de responder completa, también se pasa a la síntesis, porque otra vuelta traería lo mismo; lo mismo si su salida estructurada no es válida. La validación puede pedir una sola redacción más (`ORQ_MAX_INTENTOS_SINTESIS=2`) y después entrega la respuesta con un aviso de lo que no pasó. Cada especialista tiene un `recursion_limit` de 16 pasos: 7 vueltas de modelo y herramientas, y la respuesta.
- **Cómo se llegó a esas paradas.** En la corrida 3 de la primera versión publicada, 3 de 16 ejecuciones llegaron al tope: el analista tenía 10 pasos, pero su prompt le pide una llamada por resultado intermedio, y 6 de sus 23 aportes quedaron incompletos; el reintento partía de cero y a veces volvía a agotarse (4 veces seguidas en `soporte_horas_habiles`). Además, el supervisor llegó a pedirle al investigador tres veces seguidas la misma instrucción.
- **El rechazo de la validación vuelve al sintetizador, no al supervisor.** En la primera versión volvía al supervisor, que le atribuía al analista problemas de redacción (una cita faltante) y lo hacía recalcular hasta la regla de parada, a veces estropeando un cálculo correcto.

## Resultados

[`demo.py`](demo.py) verifica datos, no redacción: el orden de las delegaciones, las herramientas usadas, las cifras esperadas en la respuesta (±0,01; los porcentajes, con su `%`), las citas y que la validación apruebe. Hay dos grupos de 8 escenarios. Con los de **desarrollo** ajusté los prompts y encontré los bugs de arriba; los de **control** los escribí antes de esos ajustes y no los usé para cambiar nada. Tres corridas seguidas con el código final:

| Grupo | Corrida 1 | Corrida 2 | Corrida 3 |
|---|---|---|---|
| Desarrollo (82 verificaciones) | 73 · 4/8 escenarios completos | 72 · 3/8 | 76 · 4/8 |
| Control (86 verificaciones) | 83 · 6/8 | 80 · 5/8 | 81 · 5/8 |

Las paradas nuevas cortaron los bucles: ninguna de las 48 ejecuciones llegó al tope (antes, 3 de 16 en una corrida), solo 1 de 54 aportes del analista quedó incompleto y ninguna pasó de 4 delegaciones. La regla de repetición cortó una ejecución por corrida. En aciertos no hay una mejora clara: la versión anterior dio 76, 77 y 71 en desarrollo y 81, 84 y 80 en control, y la variación entre corridas es del mismo tamaño. Tampoco puedo decir que los ajustes de prompts hayan mejorado el control: antes de hacerlos también daba 5/8. [`trazas/traza_demo.log`](trazas/traza_demo.log) es la corrida 3 completa. Un escenario de control resumido:

```
Consulta: "¿Cuántos días pasan los PDF en la clase de almacenamiento estándar de S3 antes de moverse a Glacier, y qué porcentaje del plazo total de conservación (en días, años de 365) representa ese período?"
  supervisor → investigador: Faltan datos sobre el plazo de conservación de los PDF en la clase de almacenamiento estándar de S3 y el total de conservación.
  investigador · buscar_documentos(consulta='plazo de conservación de los PDF en la clase de almacenamiento estándar de S3') → [{"id": "01_arquitectura_plataforma.md#L34-39", ...
  investigador · buscar_documentos(consulta='plazo total de conservación en días o años para PDF en almacenamiento estándar antes de moverse a Glacier') → [...]
  supervisor → analista: Faltan los cálculos del porcentaje que representa el período de 90 días respecto al plazo total de conservación de 2,555 días.
  analista · calcular(expresion='(90 / 2555) * 100') → {"resultado": 3.522505}
  supervisor → sintetizador: Todos los datos necesarios fueron proporcionados por el investigador y los cálculos fueron realizados correctamente por el analista, cumpliendo con la rúbrica.
  validación (intento 1): aprobada
Respuesta: Los PDF pasan **90 días** en la clase de almacenamiento estándar de S3 antes de moverse a Glacier, lo que representa aproximadamente **3.52%** del plazo total de conservación. [...]
```

Un detalle: el investigador dijo "7 años" y el supervisor le pasó al analista "2,555 días", o sea que hizo 7 × 365 de cabeza, un cálculo que le tocaba al analista. El resultado es correcto, pero el prompt no lo impide del todo.

## Limitaciones

- **Fallas que se repiten.** El supervisor no siempre le pasa al investigador las condiciones del caso, así que el analista cuenta como caída algo que el SLA excluye: `mantenimiento_excluido` (mantenimiento programado) y `c_exclusion_sii` (caída del SII) fallan en las 3 corridas. `soporte_horas_habiles` falla en 2 de 3 porque el analista no tiene herramientas de calendario: suma horas hábiles a mano y se equivoca de día o de hora. En esas dos corridas la regla de repetición cortó el ciclo de refinamientos.
- **El supervisor no siempre revisa la coherencia que pide su rúbrica.** En la corrida 2 de `pyme_credito` el analista calculó una disponibilidad de −202,33 % y el supervisor la dio por buena; la respuesta concluyó un crédito del 50 % en vez del 10 %. La regla de repetición evita las vueltas inútiles, pero no que el supervisor finalice con un cálculo malo.
- **La validación revisa la procedencia, no que el razonamiento sea correcto.** Una cifra que sale de una herramienta pasa aunque la fórmula esté mal, y las cifras chicas casi siempre aparecen en algún documento. La respuesta de −202,33 % de `pyme_credito` pasó la validación porque esa cifra salió de una herramienta. El chequeo de corchetes obliga a redactar de nuevo muchas respuestas (`[Aporte 2]`, `[cálculo realizado]`): 25 de los 29 rechazos de las 3 corridas fueron por eso.
- **Algunas verificaciones también son débiles:** las cifras chicas sin `%` (los 2 y 3 endpoints de `c_webhooks`) pueden aparecer por casualidad, y en `rate_limit` el modelo a veces responde en solicitudes por minuto, que es correcto pero no lo que mide la demo.
- En la demo cada consulta tardó entre 14 y 49 s (mediana 25 s). No hay memoria entre consultas: cada ejecución parte con un estado nuevo.

## Extender

- **Otro especialista:** crea `agents/nuevo_agent.py` con sus herramientas y un nodo como el del analista. Agrega su nombre a `Especialista` y `Destino` en `state.py`, a `DecisionSupervisor`, al `Literal` de `enrutar_desde_supervisor` y al prompt del supervisor, y súmalo a `add_node` y a la lista de destinos de la arista condicional en `graph.py`.
- **Otra herramienta:** defínela con `@tool(parse_docstring=True)` dentro de `crear_herramientas_*`. Si falla, debe lanzar `ToolException` con un mensaje útil: vuelve al modelo como error y puede corregir. `tests/test_herramientas.py` exige que la herramienta y cada argumento tengan descripción.
- **Otros documentos:** agrégalos a `data/` y a `data/catalogo.json`; el índice se reconstruye solo al cambiar la huella.
