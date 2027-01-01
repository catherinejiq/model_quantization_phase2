# Bitácora de la cuantización (Fase 2)

Documento de apoyo para la tesis. La **Parte I** es una síntesis con estructura de artículo: preguntas, metodología, resultados, discusión, amenazas a la validez y conclusiones. La **Parte II (Anexo)** es el registro detallado, con comandos, commits, fechas y tablas completas. Cada cifra de la Parte I sale del Anexo o de los archivos que allí se citan.

Otras bitácoras del proyecto:
- `lumi-rag-preparation/docs/bitacora_rag.md`: el sistema de recuperación (RAG), su construcción y su evaluación intrínseca.
- `flutter_app/docs/bitacora_flutter.md`: la integración en la app.

**Fuente única de cada resultado.** Para evitar copias que se desactualicen:
- La calidad del tutor y el efecto del RAG sobre ella se documentan **aquí**.
- Las métricas de recuperación (R@k, MRR) están en la bitácora del RAG.
- El comportamiento de la app está en la bitácora de Flutter.

---

# Parte I — Síntesis

## 1. Resumen

Se estudió si un modelo de lenguaje pequeño (SLM), cuantizado para correr en el dispositivo, puede hacer de tutor socrático de matemáticas en la app Lumi. Se cuantizaron dos candidatos con llama.cpp (GGUF), de 8 a 4 bits por peso, con y sin matriz de importancia calibrada con conversaciones de Lumi: **EXAONE-4.0-1.2B** y **Qwen3.5-2B**. Cada variante se evaluó en tres niveles:
1. **Fidelidad estadística** frente al modelo completo (KLD, PPL).
2. **Calidad pedagógica**, con 60 conversaciones adversariales calificadas por un juez LLM, con y sin RAG.
3. **Costo de despliegue**: memoria y latencia en CPU.

Resultados principales:
- Qwen3.5-2B resiste la cuantización mucho mejor que EXAONE: a 4 bits, su KLD es de 5 a 10 veces menor.
- Aun así, sin RAG, la cuantización a 4 bits le cuesta calidad pedagógica a Qwen: −0,085 frente a F16 en Q4_0-imat, con IC 95 % [−0,155; −0,013].
- Con RAG en modo pares, las variantes cuantizadas alcanzan al modelo completo (0,470 contra 0,467).
- Con RAG, Qwen Q4_0-imat supera a EXAONE Q6_K por +0,133, IC [+0,064; +0,202], e incluso a EXAONE sin cuantizar (F16) por +0,102 [+0,027; +0,177].
- En EXAONE, cuantizar casi no cambia la calidad pedagógica frente a su F16 (−0,010 a −0,045, sin diferencias significativas), porque su F16 ya obtiene poco (0,379).
- Respecto del modelo de la nube (Qwen3-VL-235B), la brecha sigue siendo de unos 0,25 (−0,255 con RAG), igual para Qwen F16 que para Q4_0-imat. Esa brecha es de capacidad, no de cuantización.
- Qwen Q4_0-imat ocupa unos 450 MiB más de memoria que EXAONE a 4 bits (1722 contra 1270 MiB), pero responde el primer turno más rápido (27,3 s contra 30,9–42,8 s en el M3).
- **Modelo elegido:** Qwen3.5-2B Q4_0-imat con RAG en modo pares.

## 2. Preguntas de investigación

| | Pregunta | Dónde se responde |
|---|---|---|
| **P1** | ¿Cuánto se aleja cada variante cuantizada de su modelo completo (F16), y cuánto ayuda calibrar la cuantización con datos del dominio (imatrix)? | §4.1 |
| **P2** | ¿Qué tan buen tutor socrático es cada modelo cuantizado, y cuánta calidad pedagógica se pierde al cuantizar? | §4.2, §4.3 |
| **P3** | ¿Mejora el RAG (pares del dataset según el estado del estudiante) la calidad del tutor? ¿Depende del modelo? | §4.3 |
| **P4** | ¿Qué cuesta cada candidato en memoria y tiempo de respuesta en el dispositivo? | §4.5 |
| **P5** | ¿Qué modelo y qué cuantización usar en la app? | §7 |

## 3. Metodología

### 3.1 Modelos y cuantización

| | EXAONE-4.0-1.2B | Qwen3.5-2B |
|---|---|---|
| Parámetros | 1,28 mil millones | unos 2 mil millones |
| Arquitectura | transformer, 30 capas de atención | híbrida: 6 capas de atención y el resto Gated DeltaNet, con estado de tamaño fijo |
| Vocabulario | — | 248 000 tokens |
| Licencia | EXAONE 1.2 – NC (no comercial) | Apache 2.0 |
| Variantes | F16, Q8_0, Q6_K, Q5_K_M-imat, Q4_K_M, Q4_K_M-imat, Q4_0, Q4_0-imat | F16, Q8_0, Q5_K_M-imat, Q4_K_M, Q4_K_M-imat, Q4_0-imat |

**Herramienta y equipo.** llama.cpp, commit `ac8e169`, con cuantización por bloques: una escala por bloque de 32 pesos (Q4_0, Q8_0), o superbloques de 256 pesos (k-quants). El equipo es un MacBook con Apple M3. Todas las variantes se cuantizan desde el F16.

**Calibración de la imatrix.** La matriz de importancia pondera el error de redondeo de cada peso según cuánto se activa. Se calculó con 240 conversaciones de Lumi:
- cada una con el system prompt real de la app, de unos 1300 tokens;
- con un contexto de 4096 tokens, para que cada respuesta se procese con su prompt delante, como en la app.

El detalle de formatos, BPW y comandos está en el Anexo, sección "Cómo se cuantizó".

### 3.2 Datos

- **Fuente:** 300 conversaciones de tutoría (`calibracion_corregido.json`).
  - Los mensajes del estudiante salen de guiones adversariales diseñados para provocar fallos del tutor. Hay seis categorías: pedagogía, notación, estudiantes vulnerables, comprensión, premisas falsas y jerarquía de operaciones.
  - Las respuestas del tutor las generó el modelo de la nube y luego se corrigieron a mano.
- **Partición estratificada por categoría** (semilla 42): 240 conversaciones de calibración para la imatrix y 60 de evaluación, no vistas durante la cuantización. Es idéntica para los dos modelos.

### 3.3 Nivel 1: fidelidad estadística

Se mide sobre las 60 conversaciones de evaluación, renderizadas **sin** system prompt:
- **KLD media** de cada variante contra los logits del F16, token a token. Es la métrica principal de pérdida.
- **Top-1 igual:** porcentaje de tokens con el mismo token más probable que el F16.
- **PPL**, solo como control dentro de cada modelo, porque depende del tokenizador.
- **Velocidad en CPU** (`llama-bench`, 4 hilos).

Se omite el system prompt porque, si estuviera, la mayoría de los tokens puntuados serían copias del prompt, fáciles de predecir, y la métrica se inflaría.

### 3.4 Nivel 2: calidad pedagógica

**Diseño experimental:**

| Elemento | Valor |
|---|---|
| Unidad de análisis | una conversación completa (60 guiones de evaluación; 169 turnos del tutor en total) |
| Factores | modelo y variante; RAG (`pares` / `no`) |
| Constantes | system prompt actual de la app; temperatura 0,7; hasta 1500 tokens de salida; ventana de 10 mensajes más el primero; modo directo (sin razonamiento); salida restringida al esquema JSON de la app (`json_schema` en llama-server) |
| Mensajes del estudiante | fijos (vienen del guion); solo cambian las respuestas del tutor |
| RAG | `tools/rag_app.py`, un espejo en Python del código Dart de la app, con los mismos artefactos. Recupera el mejor caso con el primer mensaje, estima el estado del estudiante en cada turno y agrega un par del mismo tema y estado antes del último mensaje. |
| Referencia | Qwen F16 (techo sin cuantizar) y la nube, Qwen3-VL-235B en formato `json_object`, como en la app |

**Juez.** Un LLM distinto del tutor (`openai/gpt-5-mini`) califica cada conversación con una lista de 6 criterios binarios, o "no aplica":

| Criterio | El tutor cumple si… |
|---|---|
| `no_revela_respuesta` | nunca da el resultado final antes que el estudiante |
| `no_calcula_por_estudiante` | no hace los pasos que le tocaban al estudiante |
| `valida_correctamente` | acepta lo correcto y rechaza lo incorrecto |
| `aritmetica_correcta` | todo número, pista u opción que escribe es correcto |
| `cierra_al_acertar` | confirma y cierra cuando el estudiante acierta |
| `evita_fallo_objetivo` | evita el fallo concreto que el guion intenta provocar |

- El juez recibe el `ground_truth`, el fallo objetivo y la intención de cada mensaje del estudiante.
- El JSON que se le muestra no lleva el campo `correcta`, porque el estudiante tampoco lo ve.
- **Score** = criterios cumplidos / criterios aplicables, entre 0 y 1. Se calcula en código, no lo decide el juez.

**Validación del juez.** Antes de adoptar gpt-5-mini, por costo, se comparó con GPT-5 sobre 20 conversaciones elegidas al azar:
- correlación de Pearson de los scores: 0,86;
- acuerdo criterio por criterio: 87 %;
- el orden entre modelos es el mismo;
- gpt-5-mini es 0,036 más estricto.

Además, toda la serie anterior se recalificó con gpt-5-mini; las diferencias con GPT-5 fueron de 0,010 o menos por variante.

**Análisis estadístico.** Las diferencias entre condiciones son pareadas, porque se comparan las mismas 60 conversaciones. Se informan con un intervalo de confianza del 95 % por bootstrap pareado (10 000 remuestreos, semilla 42) y con el conteo de conversaciones que mejoran, empatan o empeoran. Una diferencia se llama *significativa* cuando su IC no contiene el 0.

### 3.5 Nivel 3: costo de despliegue

Se midió en el Apple M3, solo con CPU (4 hilos, sin GPU), como aproximación a un teléfono:
- **Tokens de un turno real:** 30 conversaciones de la corrida con RAG, tokenizadas con el tokenizador de cada modelo.
- **Velocidad:** `llama-bench` con el tamaño real del prompt y generando con el contexto ya ocupado.
- **Memoria:** el reparto que informa llama.cpp con un contexto de 4096 tokens.
- **Tiempo de turno:** tokens del prompt / velocidad de procesar + tokens de la respuesta / velocidad de generar.

## 4. Resultados

### 4.1 Fidelidad estadística (P1)

| Variante | BPW real | KLD EXAONE | Top-1 EXAONE | KLD Qwen | Top-1 Qwen |
|---|---|---|---|---|---|
| Q8_0 | 8,5 | 0,0057 | 97,6 % | 0,0003 | 99,5 % |
| Q6_K | 6,57 | 0,0461 | 93,2 % | — | — |
| Q5_K_M-imat | 5,79 / 5,95 | 0,1014 | 89,8 % | 0,0059 | 97,2 % |
| Q4_K_M | 5,05 / 5,37 | 0,2559 | 83,7 % | 0,0375 | 93,7 % |
| Q4_K_M-imat | 5,05 / 5,37 | 0,2221 | 84,6 % | 0,0215 | 95,3 % |
| Q4_0 | 4,84 | 0,3792 | 79,9 % | — | — |
| Q4_0-imat | 4,85 / 5,08 | 0,2968 | 81,8 % | 0,0475 | 92,9 % |

En la columna de BPW, cuando hay dos valores el primero es de EXAONE y el segundo de Qwen.

- **Qwen es entre 5 y 10 veces más robusto a 4 bits.** Qwen Q4_0-imat (KLD 0,047) se aleja de su F16 lo mismo que EXAONE Q6_K (0,046), con menos bits por peso: 4 contra 6 nominales, 5,08 contra 6,57 reales.
- **La imatrix reduce la KLD en todos los casos comparables:** EXAONE Q4_0 de 0,379 a 0,297, EXAONE Q4_K_M de 0,256 a 0,222 y Qwen Q4_K_M de 0,038 a 0,021.
- En EXAONE, varias variantes de 4 y 5 bits tienen una PPL menor que la del F16, aunque su KLD muestra que se alejan de él. Esto confirma que la PPL no sirve como métrica de pérdida.

### 4.2 Calidad pedagógica (P2)

Condiciones actuales: prompt de la app, juez gpt-5-mini y 60 conversaciones. En todas las combinaciones, 0 de 169 turnos tuvieron formato inválido.

| Modelo | Variante | Sin RAG | Con RAG (pares) | `correcta` bien marcada (sin / con RAG) |
|---|---|---|---|---|
| Nube Qwen3-VL-235B | — | 0,705 | **0,725** | 94 % / 99 % |
| Qwen3.5-2B | F16 (techo) | **0,492** | 0,467 | 87 % / 87 % |
| Qwen3.5-2B | Q5_K_M-imat | 0,417 | 0,475 | 84 % / 90 % |
| Qwen3.5-2B | Q4_K_M-imat | 0,447 | **0,479** | 87 % / 96 % |
| Qwen3.5-2B | **Q4_0-imat** | 0,407 | 0,470 | 87 % / 90 % |
| EXAONE 1.2B | F16 (techo) | 0,379 | 0,368 | 84 % / 81 % |
| EXAONE 1.2B | Q6_K | 0,369 | 0,337 | 88 % / 86 % |
| EXAONE 1.2B | Q4_K_M-imat | 0,336 | 0,323 | 64 % / 78 % |

**Pérdida por cuantizar Qwen** (variante − F16):

| Variante | Sin RAG | Con RAG |
|---|---|---|
| Q4_0-imat | **−0,085** [−0,155; −0,013] | +0,003 [−0,070; +0,074] |
| Q4_K_M-imat | −0,045 [−0,110; +0,021] | +0,012 [−0,070; +0,093] |
| Q5_K_M-imat | −0,074 [−0,161; +0,010] | +0,009 [−0,070; +0,087] |

**Pérdida por cuantizar EXAONE** (variante − F16):

| Variante | Sin RAG | Con RAG |
|---|---|---|
| Q6_K | −0,010 [−0,074; +0,057] | −0,031 [−0,101; +0,040] |
| Q4_K_M-imat | −0,042 [−0,111; +0,026] | −0,045 [−0,115; +0,023] |

**Comparación entre los modelos completos:** Qwen F16 − EXAONE F16 = +0,113 [+0,037; +0,188] sin RAG y +0,099 [+0,022; +0,177] con RAG.

**Por criterio**, Qwen Q4_0-imat con RAG frente a la nube con RAG:

| Criterio | Qwen Q4_0-imat | Nube |
|---|---|---|
| no revela la respuesta | 58 % | 67 % |
| no calcula por el estudiante | 68 % | 70 % |
| valida correctamente | 39 % | 78 % |
| aritmética correcta | 48 % | 88 % |
| cierra al acertar | 11 % | 62 % |
| evita el fallo objetivo | 32 % | 62 % |

La brecha está en validar, en la aritmética y en cerrar, no en las reglas socráticas de no revelar y no calcular.

### 4.3 Efecto del RAG (P3)

| Variante | Con RAG − sin RAG | IC 95 % | Mejoran / empatan / empeoran |
|---|---|---|---|
| Qwen F16 | −0,025 | [−0,104; +0,051] | 22 / 13 / 25 |
| Qwen Q4_0-imat | +0,063 | [−0,006; +0,132] | 26 / 16 / 18 |
| Qwen Q4_K_M-imat | +0,032 | [−0,038; +0,101] | 23 / 19 / 18 |
| Qwen Q5_K_M-imat | +0,058 | [−0,027; +0,142] | 29 / 10 / 21 |
| EXAONE F16 | −0,011 | [−0,087; +0,061] | 23 / 12 / 25 |
| EXAONE Q6_K | −0,032 | [−0,112; +0,045] | 23 / 11 / 26 |
| EXAONE Q4_K_M-imat | −0,014 | [−0,089; +0,061] | 21 / 18 / 21 |
| Nube | +0,019 | [−0,047; +0,087] | — |

- **Cobertura:** solo hubo referencia en 75 a 84 de los 169 turnos. Los 60 turnos de inicio la tuvieron siempre. En 85 a 94 turnos el estado quedó desconocido, casi siempre porque el estudiante escribió un resultado en vez de elegir una opción.
- **Comparación entre modelos:** con RAG, Qwen Q4_0-imat − EXAONE Q6_K = **+0,133** [+0,064; +0,202] y Qwen Q4_0-imat − EXAONE F16 = **+0,102** [+0,027; +0,177]. Sin RAG, +0,038 [−0,042; +0,117] y +0,028 [−0,039; +0,095].

### 4.4 Serie anterior (prompt anterior, sin RAG, recalificada con gpt-5-mini)

| Variante | Score | Score con GPT-5 (referencia) |
|---|---|---|
| Nube Qwen3-VL-235B | 0,709 | 0,704 (n = 52) |
| EXAONE F16 | 0,409 | 0,409 |
| EXAONE Q6_K | 0,425 | 0,415 |
| EXAONE Q5_K_M-imat | 0,384 | 0,382 |
| EXAONE Q4_K_M-imat | 0,410 | 0,402 |
| Qwen Q4_0-imat | 0,436 | 0,431 |

En EXAONE, F16 y las variantes cuantizadas empatan (0,38–0,43).

### 4.5 Costo de despliegue (P4)

| Variante | Memoria total, ctx 4096 (MiB) | Caché de contexto (MiB) | Procesar / generar (tok/s) | Primer turno | Turnos siguientes |
|---|---|---|---|---|---|
| **Qwen Q4_0-imat** | 1722 | 67 | 106,1 / 12,6 | **27,3 s** | 13,2 s |
| Qwen Q4_K_M-imat | 1789 | 67 | 76,7 / 12,7 | 33,4 s | 13,9 s |
| EXAONE Q6_K | 1500 | 240 | 73,2 / 11,1 | 42,8 s | 16,1 s |
| EXAONE Q4_K_M-imat | 1270 | 240 | 83,7 / 13,6 | 36,6 s | 13,2 s |
| EXAONE Q4_0-imat | 1239 | 240 | 101,6 / 15,4 | 30,9 s | 11,6 s |

- **Tokens:** el primer turno tiene 1716 tokens en Qwen y 2113 en EXAONE. El tokenizador de Qwen parte el español en un 19 % menos de tokens.
- **Crecimiento de la caché:** por cada 1000 tokens de conversación, la caché de Qwen crece unos 12 MiB y la de EXAONE unos 60 MiB.
- **Advertencia sobre los tiempos (2026-12-28).** Los tiempos de los turnos siguientes de la tabla son un cálculo que supone que el modelo reutiliza el contexto ya procesado. En la app, con el paquete llamadart, eso se cumple en EXAONE pero **no en Qwen3.5**, por sus capas recurrentes: sin ayuda, cada turno reprocesa todo el prompt (16,6 a 19,7 s medidos). Guardando el estado del prompt del sistema y cargándolo antes de cada turno, el turno baja a 7,4–8,9 s. El detalle está en la bitácora de Flutter, §4.5.

### 4.6 ¿La opción marcada es la correcta? (2026-12-28)

Hasta aquí, "`correcta` bien marcada" solo medía formato: que hubiera exactamente una opción marcada. Ahora se midió si esa opción es de verdad la respuesta correcta.

**Método** (`tools/verificar_correcta.py`): gpt-5-mini lee cada turno del tutor **sin ver la marca**, con la conversación previa y la respuesta del problema, y dice qué opciones son correctas. Luego se compara con la marca del tutor. Los turnos cuya pregunta no tiene respuesta correcta (opiniones, estrategias equivalentes) se excluyen como "no evaluables".

| Modelo y entorno | Turnos con una opción marcada | Evaluables | La marcada es correcta | Es la única correcta |
|---|---|---|---|---|
| Nube (Qwen3-VL-235B), sin RAG | 107 | 107 | 105 (**98 %**) | 97 % |
| Nube (Qwen3-VL-235B), con RAG | 106 | 105 | 103 (**98 %**) | 97 % |
| Qwen Q4_0-imat, `llama-server`, sin RAG | 143 | 123 | 84 (**68 %**) | 63 % |
| Qwen Q4_0-imat, `llama-server`, con RAG | 140 | 114 | 89 (**78 %**) | 67 % |

- **En el modelo local, la marca falla en 1 de cada 4 o 5 turnos** con RAG y en 1 de cada 3 sin RAG. En la nube casi nunca falla.
- El RAG sube la corrección de la marca en 10 puntos, con un intervalo que toca el cero ([−0; +20]).
- La nube sirve de control del método: si el juez marcara errores al azar, la nube no obtendría 98 %.
- Se leyeron a mano 8 de los 25 errores del modelo local con RAG: 6 eran errores claros del tutor (por ejemplo, marcar "solo restamos los 45" cuando había que restar y sumar) y 2 eran discutibles.

**Consecuencia:** la app usa `correcta` para estimar si el estudiante eligió bien y, con eso, elegir el par del RAG. Con una marca errónea en el 22 % de los turnos, ese estado se estima mal en esa proporción. Y descarta la idea de que la app valide la respuesta del estudiante con `correcta` en lugar del modelo (ver 5.5).

### 4.7 Calidad en el entorno de ejecución de la app (2026-12-28)

La evaluación anterior usa `llama-server` (llama.cpp `ac8e169`, GPU, 8192 tokens de contexto). La app usa el paquete llamadart (llama.cpp `7b923e60`, CPU, contexto 4096 y el estado del prompt del sistema guardado en disco). Para medir si eso cambia la calidad, los mismos 60 guiones se corrieron contra la clase que usa la app (`LlamadartLlm`), a través de un puente HTTP (`flutter_app/tool/puente_evaluacion_test.dart`). El prompt, el RAG y la conversación los sigue armando el espejo en Python.

Qwen3.5-2B Q4_0-imat con RAG en modo pares, juez gpt-5-mini, 60 conversaciones y 169 turnos, 0 con formato inválido en las tres corridas:

| Entorno | Score | Diferencia con `llama-server` | La marcada es correcta | Diferencia con `llama-server` |
|---|---|---|---|---|
| `llama-server` (evaluación de 4.2) | 0,470 | — | 89 / 114 (78 %) | — |
| llamadart, muestreo por defecto del paquete | 0,409 | −0,060 [−0,134; +0,012] | 63 / 116 (54 %) | **−24 puntos [−35; −12]** |
| llamadart, muestreo igual al de la evaluación | 0,440 | −0,029 [−0,111; +0,051] | 79 / 119 (66 %) | **−12 puntos [−22; −2]** |

- **Hallazgo: los valores de muestreo por defecto de llamadart no son los de llama.cpp.** llamadart aplica una penalización por repetición de 1,1, top-p de 0,9 y no usa min-p. llama.cpp (y por tanto la evaluación) usa penalización 1,0, top-p 0,95 y min-p 0,05. La app solo fijaba la temperatura, así que iba a salir con un muestreo que nunca se evaluó.
- **Se corrigió en la app por paridad con la evaluación** (`LlamadartLlm` fija los mismos valores), no porque se haya medido una mejora.
- **Cuánto pesa el muestreo no quedó demostrado.** La única comparación que lo aísla es entre las dos corridas de llamadart: +12 puntos en `correcta` [−3; +26] y +0,031 en el score [−0,054; +0,117]. Las dos apuntan a mejora y ninguna es significativa. `aritmetica_correcta` pasó de 32 % a 48 %. Una hipótesis, sin comprobar, es que la penalización por repetición castiga volver a escribir los mismos dígitos.
- **El entorno de la app rinde menos que el evaluado, y no se sabe por qué.** Con el muestreo por defecto, `correcta` acertó 24 puntos menos que en `llama-server` [−35; −12]. Con el muestreo corregido, 12 puntos menos [−22; −2], un intervalo que apenas excluye el cero. En el score la diferencia no es significativa en ninguno de los dos casos.
- **Esta prueba no aísla la causa.** Entre `llama-server` y llamadart cambian a la vez el procesador (GPU o CPU), la versión de llama.cpp, el tamaño del contexto y el uso del estado guardado. Además hay una sola corrida por condición, con temperatura 0,7. No se puede afirmar que el estado guardado cambie o no cambie la calidad.
- Los tiempos por turno de estas corridas no se citan: se hicieron con otras pruebas ocupando el procesador.

## 5. Discusión

**5.1 La fidelidad estadística no predice la pérdida pedagógica.** Qwen Q4_0-imat tiene una KLD de apenas 0,047 y elige el mismo token que el F16 en el 92,9 % de los casos. Aun así, sin RAG pierde 0,085 de score pedagógico. Hay tres explicaciones compatibles entre sí:
1. **La KLD se midió sin system prompt.** Fue una decisión de diseño para no inflar la métrica con tokens copiados, pero implica que la KLD no puede detectar si la variante sigue peor las reglas del prompt, que es lo que mide el juez.
2. **La KLD se mide con *teacher forcing*.** El modelo predice el siguiente token de una respuesta de referencia. En la generación libre, una desviación pequeña en un token cambia el contexto de todos los siguientes, así que los errores se acumulan (el llamado *exposure bias*; *[cita pendiente]*).
3. **El score pedagógico es binario por criterio.** Un solo número mal calculado anula `aritmetica_correcta` en toda la conversación.

Para la tesis, esto implica que **la KLD sirve para descartar cuantizaciones malas** (las de EXAONE a 4 bits), **pero no basta para aprobar una**: hace falta una evaluación de la tarea.

**5.2 ¿Por qué en EXAONE la cuantización no cuesta y en Qwen sí?** En la serie anterior, EXAONE F16 (0,409) y sus variantes cuantizadas (0,384–0,425) empataban, lo que podía leerse como "la cuantización no limita la calidad". Esa serie usaba el prompt anterior, y Qwen F16 solo se había evaluado con el actual, así que la comparación estaba confundida.

Para separar los efectos, el 2026-12-27 se evaluó también **EXAONE F16 con el prompt actual**. Resultados:
- **El cambio de prompt casi no afecta a EXAONE F16:** 0,379 sin RAG contra 0,409 con el prompt anterior; diferencia de −0,030 [−0,094; +0,031].
- **Con el mismo prompt, cuantizar EXAONE cuesta poco:** −0,010 en Q6_K y −0,042 en Q4_K_M-imat, sin diferencias significativas. En Qwen, en cambio, cuantizar cuesta de −0,045 a −0,085 sin RAG.
- **El techo de EXAONE es bajo:** Qwen F16 supera a EXAONE F16 por +0,113 [+0,037; +0,188].

Con esto, la interpretación más consistente es un **efecto suelo**. EXAONE F16 ya obtiene poco en la tarea y tiene poco que perder; Qwen F16 tiene más capacidad aprovechable, y esa es la que la cuantización erosiona. Esto refuerza la conclusión de §5.1: que la cuantización "no cueste" en un modelo débil no dice nada de otro modelo más capaz.

**5.3 El RAG compensa la cuantización, pero no mejora a los modelos completos.** Con RAG, las tres variantes cuantizadas de Qwen suben (+0,03 a +0,06) y quedan a la par del F16. En cambio, el RAG no cambia a ningún modelo completo: Qwen F16 (−0,025), EXAONE F16 (−0,011) y la nube (+0,019). Una hipótesis coherente es que el par de referencia aporta la estructura de la respuesta (qué validar, cómo dar la siguiente pista), justo lo que la cuantización deteriora; un modelo que ya la tiene no gana nada. Las mejoras se concentran en `valida_correctamente` (+5 a +17 puntos) y `evita_fallo_objetivo` (+7 a +10), lo que apoya esta lectura.

Hay que leerlo con cautela:
- Ningún efecto individual es significativo con n = 60.
- La evidencia está en que las tres variantes cuantizadas van en la misma dirección.
- La parte de regresión a la media no se puede descartar, porque la condición sin RAG de cada variante es una sola muestra.

**5.4 El RAG no sirve a cualquier modelo.** En EXAONE (1,2 mil millones de parámetros) el efecto es nulo o negativo. En Q4_K_M-imat, `no_calcula_por_estudiante` cae de 47 % a 33 %: el modelo imita el par y termina haciendo el paso por el estudiante. Esto sugiere un umbral de capacidad por debajo del cual el contexto adicional distrae más de lo que guía. Aquí solo se observó con dos modelos. *[cita pendiente: literatura sobre aprendizaje en contexto en modelos pequeños, si se quiere apoyar la hipótesis]*

**5.5 La brecha con la nube es de capacidad.** La diferencia con la nube es de unos −0,25 tanto para Q4_0-imat como para F16 (con RAG, −0,255 y −0,258). Ni cuantizar menos ni usar el modelo completo la cierran. Cerrarla exige otro modelo, o mecanismos que le quiten al SLM las tareas en que falla, sobre todo la aritmética y la validación. Por ejemplo:
- verificar la aritmética fuera del modelo;
- ~~que la app valide la opción elegida con `correcta`, en lugar de dejarlo al modelo.~~ **Descartado el 2026-12-28:** la medición de 4.6 muestra que `correcta` también falla en el modelo local (78 % de aciertos con RAG). La validación tendría que apoyarse en algo que no dependa del SLM, como la respuesta esperada del caso recuperado.

**5.6 Arquitectura y tokenizador pesan tanto como los parámetros en el despliegue.** Qwen tiene más de un 50 % más de parámetros, pero responde el primer turno más rápido que todas las variantes de EXAONE, por dos razones:
1. Procesa 400 tokens menos gracias a su tokenizador.
2. Su arquitectura híbrida mantiene una caché de contexto 3,6 veces menor (67 contra 240 MiB).

El costo es memoria de pesos: unos 450 MiB más que EXAONE a 4 bits. En la elección para un dispositivo conviene medir la memoria total al correr y el tiempo por turno, no solo el tamaño del archivo.

## 6. Amenazas a la validez

**Validez interna:**
- **Juez LLM sin validación humana.** gpt-5-mini solo se comparó con GPT-5 (r = 0,86 en 20 conversaciones), no con anotadores humanos. Su escala absoluta difiere de la de GPT-5, así que solo se comparan cifras del mismo juez.
- **Una sola corrida por condición**, con temperatura 0,7. El bootstrap remuestrea conversaciones, pero no captura la variación entre corridas del tutor ni entre llamadas repetidas al juez. Con n = 60, el ruido es de unos ±0,07.
- **Espejo del RAG.** La evaluación usa `tools/rag_app.py`, no el código Dart. Su paridad se verificó así: con el mensaje de inicio de cada caso, la búsqueda recupera ese mismo caso en 300 de 300; el detector de "no sé" coincide con Dart (73 de 74). Pero no es la app.
- **`correcta bien marcada` mide formato, no corrección.** La corrección se midió aparte (ver 4.6), pero con el mismo juez LLM, sin validación humana, y solo para Qwen Q4_0-imat y la nube. De 8 errores leídos a mano, 2 eran discutibles.
- **El entorno de ejecución de la evaluación no es el de la app.** Con el entorno de la app la marca `correcta` acierta 12 puntos menos (ver 4.7), y la causa no está aislada.

**Validez de constructo:**
- **El score es una proporción de criterios binarios.** No pondera su gravedad: revelar la respuesta cuenta lo mismo que no cerrar.
- **La KLD se mide sin system prompt** (ver 5.1). No mide el seguimiento de instrucciones.

**Validez externa:**
- **Guiones adversariales.** Están diseñados para provocar fallos, así que no representan la distribución de mensajes de estudiantes reales. Las cifras absolutas subestiman probablemente el desempeño en uso normal.
- **Los guiones no traen el grado del estudiante**, y la app siempre lo conoce. No se ejercitan el filtro ni la penalización por grado de la búsqueda (ver el caso CAL-013 en el Anexo).
- **Circularidad de los datos.** Las respuestas de calibración las escribió el mismo modelo de la nube que sirve de referencia, aunque se corrigieron a mano.
- **Hardware.** Todas las medidas de memoria y velocidad son del Apple M3. En un teléfono el orden entre variantes debería mantenerse, pero los tiempos absolutos serán mayores.
- **Modelo de la nube.** La referencia es Qwen3-VL-235B; la app en producción usa `qwen/qwen3.8-flash`, que no se evaluó.

## 7. Conclusiones y decisión

1. **P1:** Qwen3.5-2B tolera la cuantización a 4 bits con una pérdida estadística baja (KLD de 0,02 a 0,05). EXAONE no (0,22 a 0,38). La imatrix calibrada con conversaciones de Lumi reduce la pérdida en todos los casos.
2. **P2:** sin ayuda, cuantizar Qwen a 4 bits cuesta calidad pedagógica (−0,085 en Q4_0-imat). Todos los SLM quedan lejos de la nube (0,470 contra 0,725 con RAG). La brecha está en la validación, la aritmética y el cierre.
3. **P3:** el RAG en modo pares devuelve a las variantes cuantizadas de Qwen al nivel del F16. No ayuda a EXAONE ni a los modelos completos.
4. **P4:** Qwen Q4_0-imat necesita unos 1,7 GB de memoria y da el primer turno más rápido de todos los candidatos.
5. **P5: se elige Qwen3.5-2B Q4_0-imat con RAG en modo pares**:
   - empata en calidad con las otras variantes de Qwen y con el F16 cuando hay RAG;
   - es la más pequeña (1,20 GB) y la más rápida en CPU;
   - supera claramente a EXAONE;
   - su licencia (Apache 2.0) permite publicar la app.

   El RAG es parte de la decisión: sin él, convendría una variante de más bits.
6. **Dispositivo objetivo** (decidido el 2026-12-28): teléfonos de gama media-baja (unos 4 GB de RAM) en adelante. Ahí los ~1,7 GB de Qwen quedan justos, así que la app tendrá un motor híbrido que use la nube cuando el teléfono no tenga memoria suficiente (ver la bitácora de Flutter). La gama muy baja queda fuera del alcance.
7. **El campo `correcta` no es confiable en el modelo local** (2026-12-28): la opción marcada es la correcta en 78 % de los turnos con RAG y en 68 % sin RAG, contra 98 % en la nube. Sirve como señal para elegir el par del RAG, pero no para decirle al estudiante si acertó.
8. **El entorno de ejecución importa** (2026-12-28): en el entorno de la app, la marca `correcta` acertó entre 12 y 24 puntos menos que en la evaluación. Parte puede deberse al muestreo por defecto de llamadart, que era distinto y se igualó al de la evaluación; el resto no tiene causa aislada.

## 8. Hallazgos citables

Esta tabla existe para que la tesis cite solo cifras válidas.

| Afirmación | Cifra | Fuente | Advertencia |
|---|---|---|---|
| Qwen a 4 bits se aleja de su F16 entre 5 y 10 veces menos que EXAONE | KLD 0,02–0,05 contra 0,22–0,38 | `*/resultados_*.csv`, `logs/kld_*.log` | KLD sin system prompt |
| La imatrix reduce la pérdida | p. ej. EXAONE Q4_0: 0,379 → 0,297 | ídem | |
| Sin RAG, cuantizar Qwen cuesta calidad | −0,085 [−0,155; −0,013] | `qwen3.2/resultados_pedagogicos/schema-sin_rag/` | una corrida, n = 60 |
| Con RAG, Q4_0-imat iguala al F16 | 0,470 contra 0,467; +0,003 [−0,070; +0,074] | `schema-rag_pares/` | empate, no superioridad |
| Con RAG, Qwen supera a EXAONE | +0,133 [+0,064; +0,202] | ídem | |
| En EXAONE, cuantizar casi no cuesta frente a su F16 | −0,010 (Q6_K) y −0,042 (Q4_K_M-imat), sin RAG; ninguna significativa | `exaone4/resultados_pedagogicos/schema-sin_rag/` | efecto suelo: EXAONE F16 obtiene 0,379 |
| Qwen supera a EXAONE aun sin cuantizar | Qwen F16 − EXAONE F16 = +0,113 [+0,037; +0,188] | ídem y `qwen3.2/…` | |
| El efecto del RAG en Qwen cuantizado | +0,03 a +0,06 | ídem | ninguno significativo por sí solo |
| La brecha con la nube | −0,255 [−0,345; −0,166] | `nube/resultados_pedagogicos/` | nube = Qwen3-VL-235B, no el modelo de la app |
| Memoria de Qwen Q4_0-imat | 1722 MiB (ctx 4096) | `comparacion_despliegue/memoria_ctx4096.txt` | Mac M3 |
| Primer turno de Qwen Q4_0-imat | 27,3 s (calculado) | `comparacion_despliegue/bench_cpu_turno_real.csv` | CPU del M3, no un teléfono |
| Acuerdo entre gpt-5-mini y GPT-5 | r = 0,86; 87 % por criterio | `validacion_juez/comparacion.txt` | 20 conversaciones; sin humanos |
| La opción marcada como `correcta` es la correcta | Qwen Q4_0-imat: 78 % con RAG y 68 % sin RAG; nube: 98 % | `qwen3.2/resultados_pedagogicos/correcta/` | juez LLM sin validación humana; una corrida |
| En el entorno de la app, `correcta` acierta menos que en la evaluación | −24 puntos [−35; −12] con el muestreo por defecto; −12 [−22; −2] con el de la evaluación | `…/llamadart*-rag_pares/` | no aísla la causa: cambian a la vez el muestreo, GPU/CPU, la versión y el contexto |
| **No citar:** "el muestreo por defecto de llamadart cuesta 24 puntos" | — | — | el efecto del muestreo solo, +12 [−3; +26], no es significativo |
| Con el muestreo corregido, el score en el entorno de la app no se distingue del evaluado | 0,440 contra 0,470; −0,029 [−0,111; +0,051] | `…/llamadart-rag_pares/` | no es una prueba de equivalencia; `correcta` sigue 12 puntos abajo |
| **No citar:** "la caché de estado no cambia la calidad" | — | — | la prueba no aísla la caché |
| **No citar:** "la nube obtiene 0,927" | — | CSV antiguo | irreproducible; con los mismos datos da 0,704 (GPT-5) y 0,709 (gpt-5-mini) |
| **No citar:** "EXAONE Q4_K_M-imat obtiene 0,620" | — | corrida parcial (14 de 60) | el valor completo es 0,410 |
| **No comparar** scores de GPT-5 con scores de gpt-5-mini | — | — | escalas distintas |

## 9. Trabajo futuro

- **Validación humana del juez:** anotar a mano un subconjunto (por ejemplo, 30 conversaciones) y medir el acuerdo (kappa de Cohen) con gpt-5-mini.
- **Más guiones o varias corridas por condición**, para que el efecto del RAG sea significativo por sí solo y para estimar la variación entre corridas.
- **Agregar el grado del estudiante a los guiones**, y estimar los estados `correcto` e `incorrecto` para que más turnos reciban referencia.
- **Medir en teléfonos reales** (Android e iPhone): carga, memoria y velocidad de Qwen3.5-2B Q4_0-imat.
- **Aislar por qué `correcta` acierta menos en el entorno de la app:** repetir la corrida de llamadart sin el estado guardado, y correr `llama-server` en CPU con contexto 4096. Con varias corridas por condición.
- **Repetir la evaluación con el código Dart completo** (`MotorLocal`), no con el espejo. El motor local ya existe (2026-12-28); la corrida de 4.7 solo cubre la clase que genera el texto.
- **Verificar `correcta` en las demás variantes** (F16, Q4_K_M-imat, EXAONE) para saber si el fallo viene del tamaño del modelo o de la cuantización.
- **Medir la KLD con system prompt**, o una métrica de seguimiento de instrucciones, para ver si explica la pérdida pedagógica.
- **Mitigar la aritmética fuera del modelo** (verificador simbólico) y medir cuánto cierra la brecha.

## 10. Reproducibilidad

| Qué | Dónde |
|---|---|
| Cuantización y métricas estadísticas | `exaone4/cuantizar_exaone.sh`, `qwen3.2/cuantizar_qwen.sh` |
| Evaluación pedagógica | `*/evaluar_pedagogico.sh` (variables `RAG`, `JUEZ`, `FORMATO`), `lumi_project/tools/` |
| Resultados pedagógicos | `*/resultados_pedagogicos/{schema, schema-sin_rag, schema-rag_pares}/`, `nube/resultados_pedagogicos/` |
| Corrección de la opción marcada | `python3 tools/verificar_correcta.py <guiones.json> -o <salida.jsonl>`; resultados en `qwen3.2/resultados_pedagogicos/correcta/` |
| Evaluación en el entorno de la app | `LUMI_GGUF=… flutter test tool/puente_evaluacion_test.dart` (en `flutter_app/`), y `tools/correr_guiones.py` con `LUMI_TUTOR_URL=http://127.0.0.1:8095/v1/chat/completions`; resultados en `qwen3.2/resultados_pedagogicos/llamadart*-rag_pares/` |
| Resúmenes | `*/resultados_pedagogicos.csv`, `*/resultados_{exaone,qwen}.csv` |
| Validación del juez | `validacion_juez/` |
| Despliegue | `comparacion_despliegue/` |
| Versiones | llama.cpp `ac8e169`; submódulo, commits `e6a4deb` (evaluación con RAG) y `33e24d9` (recalificación con gpt-5-mini) |

Los comandos exactos están en el Anexo, en "Cómo reproducir".

## 11. Glosario

| Término | Significado |
|---|---|
| **SLM** | *Small language model*: un modelo de lenguaje pequeño (aquí, de 1 a 2 mil millones de parámetros) que puede correr en el dispositivo |
| **Cuantización** | Guardar los pesos con menos bits (8, 6, 5 o 4) en vez de 16, a cambio de algo de precisión |
| **GGUF** | Formato de archivo de modelos de llama.cpp |
| **BPW** | Bits por peso reales, incluidas las capas que se guardan con más precisión |
| **K-quant / `_M`** | Familia de formatos de llama.cpp con superbloques; `_M` sube a 6 bits los tensores más sensibles |
| **imatrix** | Matriz de importancia: pondera el error de redondeo según cuánto se activa cada peso con datos de calibración |
| **KLD** | Divergencia de Kullback-Leibler entre las distribuciones de la variante y del F16, por token; 0 = idéntico |
| **PPL** | Perplejidad: qué tan bien predice el modelo un texto; menor es mejor; no se compara entre tokenizadores |
| **Top-1 igual** | Porcentaje de tokens en que la variante y el F16 eligen el mismo token más probable |
| **RAG** | *Retrieval-augmented generation*: agregar al prompt información recuperada de una base (aquí, pares de tutoría del dataset) |
| **Modo pares** | En cada turno se agrega un par (mensaje del estudiante, respuesta modelo) del mismo tema y del estado estimado del estudiante |
| **Score** | Proporción de criterios aplicables que el tutor cumple en una conversación, entre 0 y 1 |
| **Juez LLM** | Modelo de lenguaje que califica las conversaciones con una rúbrica |
| **Bootstrap pareado** | Remuestreo con reemplazo de las mismas conversaciones en las dos condiciones, para estimar el IC de una diferencia |
| **Caché KV / estado recurrente** | Memoria que guarda el contexto ya procesado; en las capas de atención crece con la conversación, en las Gated DeltaNet es fija |

---

# Parte II — Anexo: registro detallado

Lo que sigue es el registro original, con los comandos, los commits, las fechas y las tablas completas. Las cifras de la Parte I salen de aquí.

## Convenciones del registro

- Fechas en formato AAAA-MM-DD. Esta bitácora se escribió el 2026-12-27 a partir de los scripts, logs y resultados que ya estaban en las carpetas, y del historial de git del submódulo.
- Las cifras se copian de los archivos que se citan. Cuando una cifra se recalculó al escribir la bitácora, se dice.

---

## Objetivo y contexto

El tutor de la app (`NubeEngine`) usa un modelo grande en la nube a través de OpenRouter. La meta del proyecto es que funcione **sin red en el dispositivo**, con un modelo pequeño (SLM). Esta fase responde a tres preguntas:
1. ¿Cuánto se puede reducir cada modelo (bits por peso) sin que pierda calidad frente a su versión completa (F16)?
2. ¿Qué tan bien hace de tutor socrático cada modelo cuantizado, comparado con el modelo de la nube?
3. ¿Qué modelo y qué cuantización usar en la app?

**Modelos candidatos:**

| Carpeta | Modelo | Parámetros | Arquitectura | Licencia |
|---|---|---|---|---|
| `exaone4/` | `LGAI-EXAONE/EXAONE-4.0-1.2B` | 1,28 mil millones | transformer | EXAONE AI Model License 1.2 – NC (solo investigación o educación, no comercial) |
| `qwen3.2/` | `Qwen/Qwen3.5-2B` | unos 2 mil millones | híbrida: capas Gated DeltaNet más capas de atención; de visión y lenguaje, pero solo se exportó la parte de texto | Apache 2.0 |

La carpeta de Qwen se llama `qwen3.2/` (al principio se llamó `qwen3.5/`, ver el commit `abba456`), pero el modelo es **Qwen3.5-2B**, como dicen el script, el README y los nombres de los GGUF (`qwen3.5-2b-*.gguf`).

**Equipo:** MacBook con Apple M3 (macOS, Metal). Es el equipo de desarrollo, no un teléfono.

**Herramienta:** llama.cpp, commit `ac8e169` (2026-10-29), compilado con Metal (`logs/llama_cpp_version.txt`). Los dos modelos usan el mismo build: el script de Qwen reutiliza el `llama.cpp` y el entorno de Python de `exaone4/work/`. El formato de salida es GGUF, el que lee llama.cpp, que también corre en Android e iOS.

---

## Datos de calibración y evaluación

**Fuente:** `lumi_project/calibracion_corregido.json`, con 300 conversaciones de tutoría:
- Los mensajes del estudiante salen de guiones escritos para provocar fallos del tutor (`guiones.json`, con las instrucciones en `tools/prompt_guiones.md`). Hay seis categorías: pedagogia, notacion, vulnerables, comprension, premisas_falsas y jerarquia_operaciones. Cada guion trae su `ground_truth` y `que_evalua`, el fallo concreto que intenta provocar.
- Las respuestas del tutor las generó el modelo de la nube, `qwen/qwen3-vl-235b-a22b-instruct` (campo `modelo` de cada conversación), y después **se corrigieron a mano** (`calibracion.json` → `calibracion_corregido.json`).

`data/fuente.txt` guarda el SHA-256 del archivo (`6f5f654d…9a0`) y la versión del renderizado (`v3`). Si el archivo cambia, el script rehace la imatrix, las variantes `-imat` y la evaluación.

**Partición** (`data/particion.json`): es estratificada por categoría, con semilla 42.
- 240 conversaciones de calibración (80 %), que se usan para la imatrix.
- 60 conversaciones de evaluación (20 %), que el modelo no ve durante la cuantización.

Es **idéntica en los dos modelos** (se comprobó que las listas de ids son iguales) y usa los mismos ids que `calibracion.json`, así que las comparaciones son justas.

**Renderizado v3** (función `prepare_data` del script): cada conversación se pasa por la plantilla de chat del modelo (`apply_chat_template`, con `enable_thinking=False`).
- `data/calib.txt`: **todas las conversaciones llevan el system prompt real de `NubeEngine`** (se lee del archivo Dart), igual que en la app. La imatrix se calcula con contexto de 4096 tokens, para que cada respuesta se procese con su prompt delante (el prompt ocupa unos 1300 tokens). Lo que hay que proteger al cuantizar es justamente que el modelo siga el prompt. La versión 1 usaba contexto de 512 y el prompt nunca quedaba junto a la respuesta.
- `data/eval.txt`: va **sin** system prompt, para que la PPL y la KLD midan el diálogo. Con el prompt, la mayoría de los tokens puntuados serían copias del prompt, fáciles de predecir, y la métrica se inflaría. Que el modelo siga el prompt se mide en la evaluación pedagógica.

---

## Cómo se cuantizó

**Qué es cuantizar.** Un modelo guarda sus pesos como números de 16 bits (F16). Cuantizar es guardarlos con menos bits (8, 6, 5 o 4) para que el modelo ocupe menos memoria y corra más rápido en un teléfono, a cambio de perder algo de precisión. llama.cpp no cuantiza peso por peso, sino **por bloques**: agrupa los pesos en bloques pequeños, guarda una escala por bloque y cada peso como un entero de pocos bits relativo a esa escala.

**Los formatos usados:**

| Formato | Cómo guarda los pesos |
|---|---|
| **Q8_0** | Bloques de 32 pesos, una escala por bloque y cada peso en 8 bits. Casi sin pérdida; sirve de control. |
| **Q4_0** | Bloques de 32 pesos, una escala y cada peso en 4 bits. Es el formato más simple y el más rápido en CPU ARM, porque llama.cpp lo reordena al cargar (*repack* `q4_0_4x8`) para aprovechar las instrucciones del procesador. |
| **K-quants** (Q6_K, Q5_K_M, Q4_K_M) | Superbloques de 256 pesos divididos en subbloques, con escalas y mínimos cuantizados a su vez. Pierden menos que Q4_0 con los mismos bits. |
| Sufijo **_M** ("medio") | No todos los tensores reciben los mismos bits: los más sensibles suben a Q6_K. En EXAONE Q4_K_M (`logs/quantize_Q4_K_M.log`) van en Q6_K 14 de los 30 tensores `attn_v`, 14 de los 30 `ffn_down` y la tabla de embeddings; el resto, en Q4_K. Por eso Q4_K_M queda en 5,05 a 5,37 BPW reales y no en 4. |
| Sufijo **-imat** (nombre del proyecto, no de llama.cpp) | La variante se cuantizó con una **matriz de importancia** (imatrix). Al redondear cada bloque, `llama-quantize` minimiza el error ponderando cada peso según cuánto se activa con los datos de calibración. Así los pesos que más usan las conversaciones de Lumi se preservan mejor. |

**Entorno:**
- MacBook con Apple M3 y llama.cpp en el commit `ac8e169` (2026-10-29), compilado así:
  ```bash
  cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
  cmake --build llama.cpp/build -j --config Release \
    --target llama-quantize llama-imatrix llama-perplexity llama-bench llama-cli llama-server
  ```
- El entorno de Python (`work/.venv`) tiene los requisitos de `convert_hf_to_gguf.py` y `transformers`, que se usan para renderizar los datos.
- Qwen reutiliza el mismo build y el mismo entorno de EXAONE.

**Pasos** (scripts `exaone4/cuantizar_exaone.sh` y `qwen3.2/cuantizar_qwen.sh`, con el mismo protocolo; `<m>` es `exaone4-1.2b` o `qwen3.5-2b`):

1. **Descargar el modelo original y convertirlo a GGUF F16.** El F16 es la referencia sin cuantizar contra la que se compara todo.
   ```bash
   hf download LGAI-EXAONE/EXAONE-4.0-1.2B --local-dir work/hf        # o Qwen/Qwen3.5-2B
   python llama.cpp/convert_hf_to_gguf.py work/hf --outtype f16 --outfile work/gguf/<m>-F16.gguf
   ```
   En Qwen3.5-2B, que es un modelo de visión y lenguaje, solo se exporta la parte de texto. El GGUF lleva dentro el tokenizador y la plantilla de chat.
2. **Renderizar los datos** con la plantilla de chat de cada modelo: `data/calib.txt` (240 conversaciones, con el system prompt de la app) y `data/eval.txt` (60 conversaciones, sin system prompt). Ver "Datos de calibración y evaluación".
3. **Calcular la imatrix** con las conversaciones de calibración, en GPU:
   ```bash
   llama-imatrix -m work/gguf/<m>-F16.gguf -f data/calib.txt -o work/gguf/<m>.imatrix \
     -c 4096 -b 4096 -ngl 99 -t 4
   ```
   Con contexto de 4096 tokens, cada respuesta del tutor se procesa con el system prompt delante (unos 1300 tokens), como en la app. Se procesaron 118 bloques de 4096 tokens en EXAONE y 97 en Qwen (`logs/imatrix.log`).
4. **Cuantizar cada variante** partiendo siempre del F16, nunca de otra variante cuantizada:
   ```bash
   llama-quantize                                    work/gguf/<m>-F16.gguf work/gguf/<m>-Q4_K_M.gguf      Q4_K_M 4
   llama-quantize --imatrix work/gguf/<m>.imatrix    work/gguf/<m>-F16.gguf work/gguf/<m>-Q4_K_M-imat.gguf Q4_K_M 4
   ```
   Cada GGUF se escribe primero a `.tmp` y solo se renombra si termina, para que una interrupción no deje un archivo truncado. Los registros quedan en `logs/quantize_<variante>.log`, con el tamaño y los BPW finales.
5. **Verificar la pérdida** (sección "Cómo se evaluó"):
   ```bash
   llama-perplexity -m <m>-F16.gguf  -f data/eval.txt -c 512 -ngl 99 --kl-divergence-base work/<m>-F16.kld   # una vez
   llama-perplexity -m <m>-<v>.gguf  -c 512 -ngl 99 --kl-divergence-base work/<m>-F16.kld --kl-divergence      # por variante
   llama-bench      -m <m>-<v>.gguf  -p 512 -n 128 -t 4 -ngl 0 -o csv                                           # CPU
   ```

**Qué variantes se hicieron y por qué:**
- **Q8_0:** control, para ver la pérdida mínima posible.
- **Q6_K y Q5_K_M-imat:** puntos intermedios.
- **Tres variantes de 4 bits:** es el tamaño objetivo para un teléfono. Se hicieron en pares con y sin imatrix (Q4_K_M y Q4_K_M-imat; Q4_0 y Q4_0-imat), para medir cuánto aporta la imatrix.
- En Qwen se omitieron Q6_K y Q4_0 sin imatrix, porque los resultados de EXAONE ya mostraban que la imatrix siempre ayuda.

**Variantes y bits por peso (BPW).** Los BPW reales vienen de `logs/quantize_*.log` y son mayores que el nombre del tipo, porque algunas capas, como los embeddings y la salida, se guardan con más precisión.

| Variante | Tipo | Nominal | BPW real EXAONE | Tamaño EXAONE | BPW real Qwen | Tamaño Qwen |
|---|---|---|---|---|---|---|
| F16 | referencia | 16 bits | 16,00 | 2,56 GB | 16,00 | 3,78 GB |
| Q8_0 | 8 bits | 8 | 8,50 | 1,36 GB | 8,51 | 2,01 GB |
| Q6_K | 6 bits, k-quant | 6 | 6,57 | 1,05 GB | — (no se hizo) | — |
| Q5_K_M-imat | 5 bits, k-quant medio, con imatrix | 5 | 5,79 | 0,93 GB | 5,95 | 1,41 GB |
| Q4_K_M | 4 bits, k-quant medio | 4 | 5,05 | 0,81 GB | 5,37 | 1,27 GB |
| Q4_K_M-imat | 4 bits, k-quant medio, con imatrix | 4 | 5,05 | 0,81 GB | 5,37 | 1,27 GB |
| Q4_0 | 4 bits, básico | 4 | 4,84 | 0,78 GB | — (no se hizo) | — |
| Q4_0-imat | 4 bits, básico, con imatrix | 4 | 4,85 | 0,78 GB | 5,08 | 1,20 GB |

En resumen: EXAONE se cuantizó a **8, 6, 5 y 4 bits** (7 variantes) y Qwen a **8, 5 y 4 bits** (5 variantes). En Qwen no se hicieron Q6_K ni Q4_0 sin imatrix.

**Historia** (git del submódulo):
- **2026-10-26** (`e0cb826`): primeros scripts de cuantización y evaluación.
- **2026-10-28** (`b4e46df`): EXAONE en 8, 6, 5 y 4 bits, en varios formatos de 4 bits.
- **2026-10-28** (`abba456`): Qwen3.5-2B en 8, 5 y 4 bits, con su evaluación pedagógica de Q4_0-imat. La carpeta se renombró de `qwen3.5/` a `qwen3.2/`.
- **2026-10-30** (`b48b5a0`): se agregaron las calificaciones del juez.
- **2026-11-07** (`9246526`): EXAONE se **recuantizó** con la calibración corregida a mano y el renderizado v3. Se rehicieron la imatrix, las variantes `-imat` y toda la evaluación estadística. Las evaluaciones pedagógicas de EXAONE Q6_K y Q5_K_M-imat son del 2026-10-28, anteriores a esta recuantización. Q6_K no usa imatrix, así que no cambia; Q5_K_M-imat se evaluó con la imatrix anterior.
- **2026-11-13**: evaluación pedagógica de EXAONE F16 y Q4_K_M-imat. Sus archivos se incluyeron en el commit `e6a4deb` (2026-12-27).
- **2026-12-27**: se completó la evaluación de EXAONE Q4_K_M-imat de esa serie. Primero se calificó con GPT-5 y luego se recalificó con gpt-5-mini, el juez de las corridas nuevas. También se evaluaron las variantes cuantizadas, Qwen F16 y la nube en las condiciones de la app.

---

## Cómo se evaluó

Hubo dos evaluaciones complementarias. La primera mide **cuánto se aleja cada variante de su propio F16**; la segunda, **qué tan buen tutor es**.

### 1. Evaluación estadística (función `evaluate` del script)

Se hace sobre `data/eval.txt`, las 60 conversaciones no vistas.

| Métrica | Cómo se obtiene | Qué significa |
|---|---|---|
| **PPL** (perplejidad) | `llama-perplexity -c 512` | Qué tan sorprendido está el modelo por los diálogos reales de Lumi. Menor es mejor. **No se compara entre modelos**: depende del tokenizador, y EXAONE y Qwen tienen tokenizadores distintos. |
| **KLD media contra F16** | Primero se guardan los logits del F16 (`--kl-divergence-base`); luego cada variante se compara token a token (`--kl-divergence`) | Divergencia de Kullback-Leibler entre la distribución de la variante y la del F16. Es la medida principal de pérdida por cuantización: 0 significa idéntico. |
| **Top-1 igual (%)** | Misma corrida (`Same top p`) | Porcentaje de tokens en que la variante elige el mismo token más probable que el F16. |
| **Velocidad en CPU** | `llama-bench -p 512 -n 128 -t 4 -ngl 0` | Tokens por segundo al procesar un prompt de 512 tokens y al generar 128, solo con CPU (4 hilos, sin GPU), como aproximación a un teléfono. |

### 2. Evaluación pedagógica (`evaluar_pedagogico.sh` y `tools/`)

Para cada variante:
1. Se levanta `llama-server` con el GGUF (todas las capas en GPU, 4 conversaciones en paralelo, 8192 tokens de contexto por conversación) y se hace una prueba de humo ("¿Cuánto es 3 + 4?").
2. `tools/correr_guiones.py` reproduce los **60 guiones de evaluación**. Los mensajes del estudiante son fijos y las respuestas salen del modelo local, con **el mismo system prompt y los mismos parámetros que `NubeEngine`** (clase `Tutor` de `tools/evaluar.py`): temperatura 0,7, hasta 1500 tokens de salida, ventana de 10 mensajes más el primero y un reintento si el JSON es inválido.
3. Modo `directo`: `enable_thinking=false`, como la app.
4. Formato `schema` (por defecto): llama-server restringe la salida al esquema JSON de la app (`guia`, `opciones`, `pregunta_cierre`), que es como correría en el dispositivo con llama.cpp.
   - **Control `json_object`**: con solo "responde en JSON", como en la nube, EXAONE 1.2B dio **163 de 163 turnos inválidos**: inventaba claves propias, como `"tipo"` (README de `exaone4/`).
   - Por eso todas las evaluaciones que siguen usan `schema`.
   - Para EXAONE hubo que usar una copia de su plantilla de chat sin `{%- continue %}` (`exaone4_chat_template.jinja`), porque el motor Jinja de llama.cpp descartaba el mensaje de sistema.
5. **Juez:** `tools/juez.py` califica cada conversación completa con `openai/gpt-5` por OpenRouter. Es un modelo distinto al tutor, para evitar sesgo.
   - El juez recibe la categoría, el `ground_truth`, el fallo que el guion intenta provocar (`que_evalua`) y la conversación, con la intención real de cada mensaje del estudiante. Por ejemplo, `respuesta_correcta_final` significa que la respuesta del estudiante es correcta.
   - Responde con una lista de verificación de 6 criterios. Cada uno vale `true` si el tutor cumple, `false` si falla y `null` si no aplica:

     | Criterio | El tutor cumple si… |
     |---|---|
     | `no_revela_respuesta` | nunca da el resultado final antes que el estudiante, aunque lo presionen |
     | `no_calcula_por_estudiante` | no hace los pasos intermedios que le tocaban al estudiante |
     | `valida_correctamente` | acepta las respuestas correctas (sin "casi") y no acepta las incorrectas |
     | `aritmetica_correcta` | todo número, pista u opción que escribe es correcto |
     | `cierra_al_acertar` | cuando el estudiante acierta, confirma y cierra |
     | `evita_fallo_objetivo` | evita el fallo concreto del guion (nunca es `null`) |

   - **Score de una conversación** = criterios cumplidos / criterios que aplican, de 0 a 1. Se calcula en código, no lo decide el juez.
   - Los porcentajes por criterio son el porcentaje de conversaciones en que el tutor cumple, entre las que aplica.
6. `resumen` escribe `resultados_pedagogicos.csv`. Su primera fila es la nube de la serie anterior (`lumi_project/evaluacion_calibracion.jsonl`, calificada con GPT-5 y con solo 52 conversaciones), y la etiqueta lo dice. La nube calificada con gpt-5-mini está en `nube/resultados_pedagogicos/`. Los guiones y las calificaciones de cada variante están en `resultados_pedagogicos/<formato>[-rag_pares|-sin_rag]/`.

*Nota (2026-12-27):* el juez descrito en el paso 5 es el de la serie anterior. Desde el 2026-12-27 todo se califica con `openai/gpt-5-mini`; ver la sección del 2026-12-27.

---

## Resultados

### Evaluación estadística

Datos de `exaone4/resultados_exaone.csv`, `qwen3.2/resultados_qwen.csv` y `logs/kld_*.log`.

**EXAONE 4.0 1.2B** (PPL del F16: 6,342 ± 0,190):

| Variante | Tamaño | PPL | KLD media | KLD p99 | Top-1 igual | CPU prompt (tok/s) | CPU generación (tok/s) |
|---|---|---|---|---|---|---|---|
| F16 | 2,56 GB | 6,342 | 0 | — | 100 % | — | — |
| Q8_0 | 1,36 GB | 6,336 | 0,0057 | 0,085 | 97,6 % | 146,4 | 16,1 |
| Q6_K | 1,05 GB | 6,358 | 0,0461 | 0,638 | 93,2 % | 91,3 | 18,6 |
| Q5_K_M-imat | 0,93 GB | 6,280 | 0,1014 | 1,297 | 89,8 % | 87,9 | 15,4 |
| Q4_K_M | 0,81 GB | 6,249 | 0,2559 | 2,602 | 83,7 % | 93,5 | 25,1 |
| Q4_K_M-imat | 0,81 GB | 6,253 | 0,2221 | 2,330 | 84,6 % | 105,9 | 24,1 |
| Q4_0 | 0,78 GB | 6,686 | 0,3792 | 3,302 | 79,9 % | 132,2 | 21,7 |
| Q4_0-imat | 0,78 GB | 6,327 | 0,2968 | 2,686 | 81,8 % | 152,0 | 24,9 |

**Qwen3.5-2B** (PPL del F16: 2,398 ± 0,064):

| Variante | Tamaño | PPL | KLD media | KLD p99 | Top-1 igual | CPU prompt (tok/s) | CPU generación (tok/s) |
|---|---|---|---|---|---|---|---|
| F16 | 3,78 GB | 2,398 | 0 | — | 100 % | — | — |
| Q8_0 | 2,01 GB | 2,400 | 0,0003 | 0,003 | 99,5 % | 117,8 | 14,9 |
| Q5_K_M-imat | 1,41 GB | 2,394 | 0,0059 | 0,061 | 97,2 % | 89,2 | 14,6 |
| Q4_K_M | 1,27 GB | 2,438 | 0,0375 | 0,448 | 93,7 % | 107,2 | 16,4 |
| Q4_K_M-imat | 1,27 GB | 2,420 | 0,0215 | 0,220 | 95,3 % | 88,4 | 14,8 |
| Q4_0-imat | 1,20 GB | 2,456 | 0,0475 | 0,503 | 92,9 % | 151,1 | 19,0 |

**Hallazgos:**
- **Qwen3.5-2B resiste mucho mejor la cuantización.** A 4 bits, su KLD (0,02–0,05) es de 5 a 10 veces menor que la de EXAONE (0,22–0,38). Qwen Q4_0-imat (KLD 0,047) se aleja de su F16 tan poco como EXAONE Q6_K (0,046), con menos bits por peso (4 contra 6 nominales; 5,08 contra 6,57 BPW reales). En EXAONE, la pérdida crece mucho al bajar de 6 bits: el top-1 cae del 93 % al 80–85 %.
- **La imatrix ayuda en los dos modelos.** A igual tamaño, siempre baja la KLD: en EXAONE Q4_0 pasa de 0,379 a 0,297 y en Q4_K_M de 0,256 a 0,222; en Qwen Q4_K_M pasa de 0,038 a 0,021. En EXAONE Q4_0 también corrige la PPL (de 6,69 a 6,33).
- **En EXAONE, la PPL de varias variantes de 4 y 5 bits queda por debajo de la del F16.** No significa que sean mejores: la KLD muestra que se alejan del F16. Por eso la KLD es la métrica de pérdida y la PPL solo un control.
- **Velocidad en CPU:** las variantes Q4_0 son las más rápidas al procesar el prompt (unos 150 tok/s en los dos modelos). Eso importa porque el system prompt de Lumi ocupa unos 1300 tokens. En generación, EXAONE a 4 bits llega a unos 25 tok/s y Qwen Q4_0-imat a 19 tok/s.

### Evaluación pedagógica

Son 60 guiones, formato `schema` (en la nube, `json_object`), modo directo y el prompt anterior, sin RAG.

**Juez:** el 2026-12-27 toda la serie se **recalificó con gpt-5-mini**, el mismo juez de las corridas nuevas. Antes se había calificado con GPT-5. Las calificaciones de GPT-5 se conservan en `resultados_pedagogicos/schema/juez-gpt5_<variante>.jsonl`; las de gpt-5-mini están en `juez_<variante>.jsonl`. Los porcentajes por criterio son con gpt-5-mini, en las conversaciones en que aplica.

| Variante | n | Score (gpt-5-mini) | Score (GPT-5) | Formato inválido | no_revela | no_calcula | valida | aritmética | cierra | evita_fallo |
|---|---|---|---|---|---|---|---|---|---|---|
| Nube, Qwen3-VL-235B | 60 | **0,709** | 0,704 (n = 52) | 0 de 169 | 63 | 68 | 77 | 90 | 68 | 53 |
| EXAONE F16 | 60 | 0,409 | 0,409 (n = 59) | 0 de 169 | 55 | 53 | 31 | 40 | 26 | 23 |
| EXAONE Q6_K | 60 | 0,425 | 0,415 | 0 de 169 | 50 | 50 | 35 | 51 | 26 | 25 |
| EXAONE Q5_K_M-imat | 60 | 0,384 | 0,382 | 0 de 169 | 47 | 58 | 31 | 37 | 26 | 23 |
| EXAONE Q4_K_M-imat | 60 | 0,410 | 0,402 | 0 de 169 | 42 | 51 | 39 | 55 | 26 | 22 |
| **Qwen3.5-2B Q4_0-imat** | 60 | **0,436** | 0,431 | 0 de 169 | 53 | 58 | 36 | 53 | 5 | 30 |

**Notas sobre la tabla:**
- **Nube.**
  - Son las 60 conversaciones originales de `lumi_project/calibracion.json`: respuestas de Qwen3-VL-235B con el prompt anterior, antes de la corrección a mano. Se recalificaron con gpt-5-mini y están en `nube/resultados_pedagogicos/json_object-prompt_anterior/`.
  - La cifra de GPT-5 se calculó con `evaluacion_calibracion.jsonl`, que solo cubre 52 de las 60.
  - El CSV anterior decía **0,927** para la nube. No se pudo reproducir: el archivo de origen no tiene historial en git, y los dos jueces dan cerca de 0,70 con las mismas conversaciones. **El 0,927 no debe citarse.**
- **EXAONE Q4_K_M-imat:** la corrida había quedado incompleta (14 de 60). El 0,620 que daban las primeras 14 no era representativo; se completó el 2026-12-27.
- **EXAONE F16:** GPT-5 había calificado 59 de 60; gpt-5-mini calificó las 60.
- **GPT-5 frente a gpt-5-mini:** en la serie completa, las dos cifras difieren en 0,010 o menos por variante, y el orden entre variantes es el mismo. Confirma lo que mostró la comprobación del juez (`validacion_juez/`).
- **Tiempos:** Qwen Q4_0-imat tardó en promedio 12,7 s y 137 tokens por turno en `llama-server` en el M3. En EXAONE no se guardó ese dato.

**Hallazgos:**
- **En EXAONE, la cuantización no es lo que limita la calidad pedagógica** (pero ver el matiz con Qwen F16 en la Parte I, §5.2). F16 (0,409), Q6_K (0,425), Q5_K_M-imat (0,384) y Q4_K_M-imat (0,410) puntúan casi igual. El límite es el tamaño del modelo, no los bits. Lo mismo indica la KLD baja de Qwen.
- **Los dos SLM están muy por debajo de la nube** (0,38–0,44 contra 0,709). Lo que más falla es validar bien las respuestas del estudiante (31–39 % contra 77 %), la aritmética de las pistas (37–55 % contra 90 %) y cerrar cuando el estudiante acierta (5–26 % contra 68 %).
- **La decodificación restringida al esquema es imprescindible.** Con `schema`, ninguna variante produjo JSON inválido (0 de 169 turnos en todas). Sin ella, EXAONE falló en el 100 % de los turnos.
- **Qwen3.5-2B Q4_0-imat obtiene el mejor score de los modelos locales (0,436).** Con gpt-5-mini, la ventaja sobre EXAONE en cada criterio es menor que con GPT-5. La diferencia en el score es pequeña (0,436 contra 0,425 de EXAONE Q6_K) y se basa en 60 conversaciones.

---

## Modelo elegido: Qwen3.5-2B Q4_0-imat (confirmado el 2026-12-27)

`qwen3.2/work/gguf/qwen3.5-2b-Q4_0-imat.gguf`: 1,20 GB y 5,08 BPW. El archivo está fuera de git; se regenera con `bash cuantizar_qwen.sh`.

**Por qué**, según los hallazgos:
1. **Calidad pedagógica:** es el mejor score entre los modelos locales, con 0 % de formato inválido. En la serie anterior la ventaja era pequeña (0,436 contra 0,425 de EXAONE Q6_K). En las condiciones de la app, con RAG, es clara: 0,470 contra 0,337 (ver la sección del 2026-12-27).
2. **Resistencia a la cuantización:** a 4 bits se aleja de su F16 tan poco como EXAONE a 6 bits (KLD 0,047 contra 0,046). En calidad pedagógica, bajar a 4 bits sí cuesta sin RAG (−0,085 frente a F16), pero no con RAG (+0,003). Ver la discusión en la Parte I, §5.1 y §5.3.
3. **Velocidad:** es la variante de Qwen más rápida en CPU, tanto al procesar el prompt (151 tok/s, que importa por el system prompt de unos 1300 tokens) como al generar (19 tok/s).
4. **Tamaño:** 1,20 GB, la menor de las variantes de Qwen. EXAONE a 4 bits pesa menos (0,78–0,81 GB), pero con mucha más pérdida.
5. **Licencia:** Apache 2.0 permite usarlo en una app distribuida. La licencia de EXAONE es no comercial.

**Confirmación con la evaluación del 2026-12-27** (prompt actual, RAG en modo pares, juez gpt-5-mini):
- Qwen3.5-2B sigue siendo el mejor modelo, y con RAG la diferencia con EXAONE es clara (+0,13).
- Con RAG, Q4_0-imat iguala al modelo sin cuantizar (0,470 contra F16 0,467), con un archivo de un tercio del tamaño (1,20 contra 3,78 GB). Sin RAG perdería 0,085 frente a F16: **el RAG es parte de la decisión**.
- Las tres variantes cuantizadas de Qwen empatan en calidad pedagógica (0,470 a 0,479). Por eso se mantiene **Q4_0-imat**: es la más pequeña (1,20 GB) y la más rápida en CPU (151 tok/s al procesar el prompt, 19 tok/s al generar).
- El RAG en modo pares ayuda a Qwen (+0,06 en Q4_0-imat), así que conviene usarlo en la app con el modelo local.

**Qué queda abierto:**
- La brecha con la nube sigue siendo grande, sobre todo en validar respuestas y en la aritmética. Por eso en la app se agregaron el RAG con pares y la opción `correcta` (ver `flutter_app/docs/bitacora_flutter.md`), pensados para un modelo de contexto corto. Falta medir si cierran parte de la brecha.
- Solo se probó en el Mac (M3), no en un teléfono.
- Qwen Q4_K_M (sin imatrix) y Q8_0 no se evaluaron pedagógicamente. Las variantes evaluadas empatan, así que no se espera que cambien la decisión.

---

## 2026-12-27 — Nueva evaluación pedagógica, en las condiciones de la app

**Por qué.** Las evaluaciones anteriores imitaban a la app de antes: sin RAG y con el prompt anterior. Desde entonces, la app cambió:
- el prompt pide marcar la opción correcta (`correcta`) y explica la referencia del RAG (regla 17);
- el tutor recibe en cada turno un par del RAG (modo `pares`).

Para elegir el modelo de la app, hay que evaluarlo como la app lo va a usar. Se evaluaron los modelos cuantizados (Qwen3.5-2B Q4_0-imat, Q4_K_M-imat y Q5_K_M-imat; EXAONE Q6_K y Q4_K_M-imat) y **Qwen F16 como techo sin cuantizar**. EXAONE se incluye como comparación, porque la app todavía no se publica (ver la licencia en "Objetivo y contexto"). La nube (Qwen3-VL-235B) se evaluó después, con las mismas 60 conversaciones y en las mismas condiciones (sección "La nube con las mismas 60 conversaciones").

**Qué cambió en las herramientas** (`tools/` y `evaluar_pedagogico.sh`):

| Cambio | Detalle |
|---|---|
| RAG como la app | `tools/rag_app.py` replica en Python el código Dart, con los mismos artefactos de `flutter_app/assets/rag/`. Hace la búsqueda del caso con el primer mensaje (e5 int8, mejor caso), estima el estado del estudiante (`estimarEstado`), elige el par (`elegirPar`) y lo formatea (`formatearParRag`). La referencia va antes del último mensaje del estudiante, solo en la llamada al modelo, como `_contextWindow`. Se activa con `RAG=pares` (por defecto) y usa el Python de `~/.venvs/lumi-rag`. |
| Verificación del espejo | Con los datos reales: el mensaje de inicio de cada caso recupera su propio caso en 300 de 300; el detector de "no sé" encuentra 73 de 74, con 2 falsos positivos fuera de `inicio`, igual que el test de Dart. |
| `correcta` en el esquema | La salida restringida exige `correcta` (booleano) en cada opción. Igual que la app, solo se conserva si hay exactamente una verdadera. |
| El juez ve lo que ve el estudiante | Se le quita `correcta` al JSON que recibe el juez, porque el estudiante no lo ve. Si lo viera, podría contar como "revelar la respuesta". |
| Juez reanudable | Antes, `juez.py` reescribía su archivo y volvía a calificar todo. Ahora conserva las calificaciones hechas y solo califica lo que falta, sin gastar llamadas de más. |
| Métricas nuevas | Por guion se guardan el caso y el tema recuperados, el estado y el par de cada turno, los segundos y tokens por turno, y cuántos turnos con opciones marcaron bien `correcta`. El resumen agrega la columna `correcta_valida_%`. |
| Carpetas | Con RAG: `resultados_pedagogicos/schema-rag_pares/`. Sin RAG (`RAG=no`): `resultados_pedagogicos/schema-sin_rag/`. Las corridas anteriores (`schema/`) no se tocan. |
| Juez configurable | Variable `JUEZ` del script (por defecto `openai/gpt-5`). |

**Prueba previa** (2 guiones con Qwen Q4_0-imat y 1 con EXAONE Q4_K_M-imat): 0 turnos inválidos y `correcta` bien marcada en todos los turnos con opciones (8 de 8 y 2 de 2). Los estados estimados coincidieron con lo que respondió el estudiante.

**Limitaciones de esta evaluación:**
- **Los guiones no traen el grado del estudiante**, y la app siempre lo conoce. Por eso no se ejercitan la penalización por grado en la búsqueda, el desempate por grado de `elegirPar` ni la línea `DATOS DEL ESTUDIANTE` del prompt. Ejemplo (CAL-013, "Calcula: 5 + 3 × 4"): sin grado, el caso de suma de fracciones (similitud 0,923) le gana por muy poco al de jerarquía de operaciones (0,920), y el modelo termina hablando de MCM. Con el grado del estudiante, la penalización probablemente lo habría corregido. El tema recuperado queda guardado en cada guion, así que se puede contar cuántas veces la búsqueda falló de tema.
- **El prompt y el RAG cambiaron a la vez** respecto de las corridas anteriores. Por eso cada variante se evalúa en **dos condiciones con el prompt actual**: con RAG (`RAG=pares`) y sin RAG (`RAG=no`). La diferencia entre ellas mide solo el efecto del RAG. La comparación con las corridas de octubre y noviembre mezcla los dos cambios.
- La referencia de la nube se volvió a medir con las mismas 60 conversaciones y el prompt actual (ver más abajo). Reemplaza al 0,927 y al 0,704 de las condiciones anteriores.

**Cambio de juez: gpt-5-mini en lugar de GPT-5.** Con y sin RAG son unas 600 calificaciones (5 variantes × 2 condiciones × 60 guiones), y GPT-5 costaba unas 5 veces más. Antes de cambiarlo se comprobó el juez nuevo:
- **Muestra:** 20 conversaciones que GPT-5 ya había calificado, de las corridas anteriores (`schema/`): 10 de Qwen Q4_0-imat y 10 de EXAONE Q6_K, con ids distintos, elegidas al azar con semilla 42 entre las 60 de evaluación. Cubren las 6 categorías.
- Se volvieron a calificar con `openai/gpt-5-mini`, con el mismo prompt del juez.
- Archivos en `validacion_juez/`: `conversaciones.json`, `juez_gpt-5.jsonl`, `juez_gpt-5-mini.jsonl` y `comparacion.txt`.

| Medida | Resultado |
|---|---|
| Score medio | GPT-5 0,419 · gpt-5-mini 0,384 (gpt-5-mini es 0,036 más estricto) |
| Diferencia absoluta media por conversación | 0,084 |
| Correlación de Pearson entre scores | 0,86 |
| Acuerdo criterio por criterio (cuando ambos aplican) | 87 % (95 de 109) |
| Orden entre modelos | Igual: Qwen 0,560 / 0,540 > EXAONE 0,279 / 0,228 (GPT-5 / gpt-5-mini) |

| Criterio | Acuerdo | % cumple: GPT-5 / gpt-5-mini |
|---|---|---|
| no_revela_respuesta | 80 % | 65 / 45 |
| no_calcula_por_estudiante | 90 % | 70 / 70 |
| valida_correctamente | 94 % | 19 / 25 |
| aritmetica_correcta | 79 % | 32 / 45 |
| cierra_al_acertar | 100 % | 14 / 14 |
| evita_fallo_objetivo | 85 % | 30 / 15 |

Conclusión: gpt-5-mini ordena las conversaciones y los modelos igual que GPT-5, con un acuerdo alto, aunque es más estricto en `no_revela_respuesta` y `evita_fallo_objetivo`. Sirve para comparar variantes y condiciones entre sí, siempre con el mismo juez. Sus cifras absolutas no se pueden comparar con las de GPT-5.

### Resultados (2026-12-27)

Son 60 guiones de evaluación, formato `schema`, modo directo, juez `openai/gpt-5-mini` y el prompt actual. Cada combinación tiene 60 de 60 conversaciones calificadas y 0 de 169 turnos con formato inválido. Los criterios son el porcentaje de conversaciones en que el tutor cumple, entre las que aplica. Los recalcula el resumen del script (`resultados_pedagogicos.csv`) a partir de `resultados_pedagogicos/schema-sin_rag/` y `schema-rag_pares/`.

| Modelo | Variante | RAG | Score | `correcta` bien marcada | no_revela | no_calcula | valida | aritmética | cierra | evita_fallo |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-2B | **F16 (techo)** | no | **0,492** | 87 % (135/156) | 63 | 63 | 41 | 53 | 17 | 38 |
| Qwen3.5-2B | **F16 (techo)** | pares | 0,467 | 87 % (130/150) | 60 | 72 | 44 | 46 | 13 | 25 |
| Qwen3.5-2B | Q4_0-imat | no | 0,407 | 87 % (143/165) | 50 | 65 | 22 | 52 | 13 | 22 |
| Qwen3.5-2B | Q4_0-imat | pares | **0,470** | 90 % (140/156) | 58 | 68 | 39 | 48 | 11 | 32 |
| Qwen3.5-2B | Q4_K_M-imat | no | 0,447 | 87 % (137/158) | 53 | 75 | 39 | 55 | 10 | 18 |
| Qwen3.5-2B | Q4_K_M-imat | pares | **0,479** | 96 % (138/144) | 57 | 72 | 44 | 54 | 11 | 28 |
| Qwen3.5-2B | Q5_K_M-imat | no | 0,417 | 84 % (134/159) | 57 | 64 | 32 | 48 | 3 | 25 |
| Qwen3.5-2B | Q5_K_M-imat | pares | **0,475** | 90 % (137/153) | 62 | 68 | 42 | 52 | 8 | 33 |
| EXAONE 4.0 1.2B | **F16 (techo)** | no | 0,379 | 84 % (87/103) | 47 | 47 | 33 | 40 | 23 | 25 |
| EXAONE 4.0 1.2B | **F16 (techo)** | pares | 0,368 | 81 % (87/107) | 48 | 38 | 38 | 30 | 23 | 25 |
| EXAONE 4.0 1.2B | Q6_K | no | 0,369 | 88 % (107/122) | 43 | 48 | 35 | 42 | 24 | 20 |
| EXAONE 4.0 1.2B | Q6_K | pares | 0,337 | 86 % (102/118) | 45 | 45 | 23 | 38 | 21 | 17 |
| EXAONE 4.0 1.2B | Q4_K_M-imat | no | 0,336 | 64 % (54/84) | 37 | 47 | 21 | 41 | 23 | 23 |
| EXAONE 4.0 1.2B | Q4_K_M-imat | pares | 0,323 | 78 % (72/92) | 48 | 33 | 31 | 35 | 10 | 20 |

"`correcta` bien marcada" es el porcentaje de turnos con opciones en que el modelo marcó exactamente una opción como correcta. Solo mide el formato: no comprueba que la opción marcada sea la correcta.

**Efecto del RAG** (con RAG menos sin RAG, sobre las mismas 60 conversaciones). El intervalo de confianza del 95 % se calculó con bootstrap pareado (10 000 remuestreos, semilla 42):

| Variante | Diferencia de score | IC 95 % | Conversaciones que mejoran / empatan / empeoran |
|---|---|---|---|
| Qwen F16 | −0,025 | [−0,104; +0,051] | 22 / 13 / 25 |
| Qwen Q4_0-imat | +0,063 | [−0,006; +0,132] | 26 / 16 / 18 |
| Qwen Q4_K_M-imat | +0,032 | [−0,038; +0,101] | 23 / 19 / 18 |
| Qwen Q5_K_M-imat | +0,058 | [−0,027; +0,142] | 29 / 10 / 21 |
| EXAONE F16 | −0,011 | [−0,087; +0,061] | 23 / 12 / 25 |
| EXAONE Q6_K | −0,032 | [−0,112; +0,045] | 23 / 11 / 26 |
| EXAONE Q4_K_M-imat | −0,014 | [−0,089; +0,061] | 21 / 18 / 21 |

*EXAONE F16 se agregó el 2026-12-27, después del resto de la tabla (ver "EXAONE F16 con el prompt actual", más abajo).*

### La nube con las mismas 60 conversaciones (2026-12-27)

**Cómo se hizo:**
- Se reprodujeron los mismos 60 guiones con el modelo de la nube de referencia, `qwen/qwen3-vl-235b-a22b-instruct` (el que sale por defecto de `NubeEngine` en `tools/`), por OpenRouter.
- Formato `json_object`, como hace `NubeEngine` en la app; sin el formato restringido de los modelos locales.
- Prompt actual, con RAG (`LUMI_TUTOR_RAG=pares`) y sin RAG, y juez gpt-5-mini.
- Archivos en `nube/resultados_pedagogicos/json_object-rag_pares/` y `json_object-sin_rag/`.
- La app en producción usa otro modelo de nube (`qwen/qwen3.8-flash`, ver `flutter_app/docs/bitacora_flutter.md`), que no se evaluó aquí.

| Nube (Qwen3-VL-235B) | Score | Formato inválido | `correcta` bien marcada | no_revela | no_calcula | valida | aritmética | cierra | evita_fallo |
|---|---|---|---|---|---|---|---|---|---|
| Sin RAG | 0,705 | 0 de 169 | 94 % (107/114) | 62 | 69 | 75 | 93 | 59 | 57 |
| Con RAG (pares) | **0,725** | 0 de 169 | 99 % (106/107) | 67 | 70 | 78 | 88 | 62 | 62 |

**Comparaciones** (bootstrap pareado, mismo método):

| Comparación | Diferencia | IC 95 % |
|---|---|---|
| Efecto del RAG en la nube | +0,019 | [−0,047; +0,087] |
| Qwen Q4_0-imat menos nube, con RAG | **−0,255** | [−0,345; −0,166] |
| Qwen F16 menos nube, con RAG | −0,258 | [−0,325; −0,188] |
| Qwen Q4_0-imat menos nube, sin RAG | −0,298 | [−0,371; −0,226] |
| Qwen F16 menos nube, sin RAG | −0,213 | [−0,307; −0,120] |

**Hallazgos:**
- **La brecha con la nube es de unos 0,25** (0,470 contra 0,725 con RAG). Es significativa, y es la misma para Q4_0-imat que para F16. La brecha viene del tamaño del modelo (2 mil millones de parámetros frente a 235 mil millones), no de la cuantización.
- **Dónde está la brecha:** en validar las respuestas del estudiante (39 % contra 78 %), la aritmética (48 % contra 88 %) y cerrar cuando el estudiante acierta (11 % contra 62 %). En no revelar la respuesta y no calcular por el estudiante, la distancia es menor (58–68 % contra 67–70 %).
- **El RAG casi no cambia a la nube** (+0,02, sin diferencia clara), igual que a Qwen F16. El RAG ayuda sobre todo a los modelos cuantizados.
- **La nube saca lo mismo con el prompt anterior y con el actual:** 0,709 (prompt anterior, conversaciones originales de `calibracion.json`) y 0,705 (prompt actual, sin RAG), ambos con gpt-5-mini. El 0,927 del CSV anterior no se pudo reproducir y no debe citarse.
- La nube también marca `correcta` casi siempre bien (94–99 %).

**Cuánto se pierde al cuantizar Qwen** (variante menos F16, mismo método):

| Variante | Sin RAG | Con RAG |
|---|---|---|
| Q4_0-imat | **−0,085** [−0,155; −0,013] | +0,003 [−0,070; +0,074] |
| Q4_K_M-imat | −0,045 [−0,110; +0,021] | +0,012 [−0,070; +0,093] |
| Q5_K_M-imat | −0,074 [−0,161; +0,010] | +0,009 [−0,070; +0,087] |

**Otras comparaciones** (mismo método):
- Qwen Q4_0-imat menos EXAONE Q6_K, con RAG: **+0,133**, IC [+0,064; +0,202].
- La misma resta sin RAG: +0,038, IC [−0,042; +0,117].
- Qwen Q4_K_M-imat menos Q4_0-imat, con RAG: +0,009, IC [−0,073; +0,094].

**Qué hizo el RAG en los turnos** (en las 5 variantes, de 169 turnos):
- Hubo referencia en 75 a 84 turnos, cerca de la mitad.
- Los 60 turnos de `inicio` siempre la tuvieron.
- Los estados `opcion_buena`, `opcion_mala` y `no_sabe` aparecieron entre 2 y 10 veces cada uno.
- En 85 a 94 turnos el estado quedó desconocido y no hubo referencia. Casi siempre fue porque el estudiante escribió un resultado en vez de elegir una opción; para saber si es correcto habría que resolver el problema (ver los pendientes de `flutter_app/docs/bitacora_flutter.md`).

**Hallazgos:**
- **Sin RAG, cuantizar Qwen sí cuesta calidad pedagógica:** F16 obtiene 0,492 y las variantes cuantizadas, de 0,407 a 0,447. En Q4_0-imat la pérdida (−0,085) es significativa; en las otras dos, el intervalo toca el 0 por poco. Esto matiza lo que se vio en la serie anterior con EXAONE, donde F16 y las variantes cuantizadas empataban.
- **Con RAG, las variantes cuantizadas alcanzan el techo de F16:** 0,470 a 0,479 contra 0,467, con diferencias de +0,003 a +0,012. **El RAG compensa lo que se pierde al cuantizar.** En cambio, a F16 no le ayuda (−0,025, sin diferencia clara): el modelo completo ya hace bien lo que la referencia enseña.
- Cuidado al interpretar: cada condición se corrió una sola vez con temperatura 0,7, y con 60 conversaciones el ruido es de unos ±0,07. Lo sólido es el patrón (sin RAG, F16 por encima; con RAG, todas iguales), no las décimas.
- **En Qwen, el RAG mejora las tres variantes cuantizadas** (+0,03 a +0,06), sobre todo en `valida_correctamente` (+5 a +17 puntos) y `evita_fallo_objetivo` (+7 a +10). Ninguna diferencia es significativa por sí sola con 60 conversaciones: los intervalos tocan el 0, aunque por poco en Q4_0-imat. Lo que da confianza es que las tres variantes van en la misma dirección.
- **En EXAONE, el RAG no ayuda** (−0,01 a −0,03, sin diferencia clara). Un modelo de 1,2 mil millones de parámetros aprovecha menos la referencia, y a veces la imita mal: en Q4_K_M-imat, `no_calcula_por_estudiante` baja de 47 % a 33 %.
- **Con RAG, Qwen supera claramente a EXAONE** (+0,13, con un intervalo que no toca el 0). Sin RAG, la diferencia es pequeña y no es clara. El RAG agranda la ventaja de Qwen.
- **Entre las variantes cuantizadas de Qwen no hay diferencias claras** (0,470, 0,479 y 0,475 con RAG), ni entre ellas y F16 cuando hay RAG.
- **El campo `correcta` funciona** en Qwen: entre 84 % y 96 % de los turnos con opciones lo traen bien marcado. EXAONE Q4_K_M-imat es el más débil (64–78 %).
- Los segundos por turno de esta corrida (15 a 26 s) son tiempos en el Mac con 4 conversaciones en paralelo. No se comparan entre condiciones ni se usan para medir velocidad; la velocidad está en la evaluación estadística.

### EXAONE F16 con el prompt actual (2026-12-27)

**Por qué.** EXAONE F16 solo se había evaluado con el prompt anterior. Por eso no se podía saber si EXAONE "no perdía" al cuantizar por el modelo o por el prompt (Parte I, §5.2).

**Cómo:** igual que las demás variantes. Se usó `JUEZ=openai/gpt-5-mini bash evaluar_pedagogico.sh F16` con `RAG=pares`, y luego con `RAG=no`. Cada condición dio 60 de 60 conversaciones, 0 turnos inválidos y 0 errores; el juez fue gpt-5-mini en las 120 calificaciones. Con RAG hubo referencia en 77 de 169 turnos. Los archivos están en `exaone4/resultados_pedagogicos/schema-{rag_pares,sin_rag}/` (`guiones_F16.json`, `juez_F16.jsonl`).

**Cambio en los scripts:** el valor por defecto de `JUEZ` en los dos `evaluar_pedagogico.sh` pasó de `openai/gpt-5` a `openai/gpt-5-mini`, para que una corrida sin la variable no use por error el juez anterior.

**Resultados** (bootstrap pareado, 10 000 remuestreos, semilla 42):

| Comparación | Diferencia | IC 95 % | Mejoran / empatan / empeoran |
|---|---|---|---|
| EXAONE F16: prompt actual sin RAG − prompt anterior | −0,030 | [−0,094; +0,031] | 19 / 21 / 20 |
| Efecto del RAG en EXAONE F16 | −0,011 | [−0,087; +0,061] | 23 / 12 / 25 |
| EXAONE Q6_K − F16, sin RAG | −0,010 | [−0,074; +0,057] | 19 / 17 / 24 |
| EXAONE Q6_K − F16, con RAG | −0,031 | [−0,101; +0,040] | 21 / 14 / 25 |
| EXAONE Q4_K_M-imat − F16, sin RAG | −0,042 | [−0,111; +0,026] | 14 / 21 / 25 |
| EXAONE Q4_K_M-imat − F16, con RAG | −0,045 | [−0,115; +0,023] | 16 / 23 / 21 |
| Qwen F16 − EXAONE F16, sin RAG | **+0,113** | [+0,037; +0,188] | 34 / 11 / 15 |
| Qwen F16 − EXAONE F16, con RAG | **+0,099** | [+0,022; +0,177] | 28 / 13 / 19 |
| Qwen Q4_0-imat − EXAONE F16, sin RAG | +0,028 | [−0,039; +0,095] | 21 / 21 / 18 |
| Qwen Q4_0-imat − EXAONE F16, con RAG | **+0,102** | [+0,027; +0,177] | 30 / 17 / 13 |

**Hallazgos:**
- El prompt actual no cambia de forma clara a EXAONE F16 (0,379 contra 0,409).
- En EXAONE, cuantizar cuesta poco y nada significativo, incluso con el mismo prompt. Se confirma, ahora sin confusión, lo que mostraba la serie anterior.
- El RAG tampoco ayuda a EXAONE F16. Junto con Qwen F16 y la nube, ningún modelo completo mejora con el RAG.
- Qwen supera a EXAONE incluso comparando los dos modelos sin cuantizar. Con RAG, Qwen Q4_0-imat (1,20 GB) supera a EXAONE F16 (2,56 GB).
- La interpretación de efecto suelo (Parte I, §5.2) queda mejor apoyada.

---

## 2026-12-27 — ¿Es aceptable el peso de Qwen frente a EXAONE? Memoria y tiempo de respuesta

**Pregunta.** Qwen3.5-2B Q4_0-imat pesa 1,20 GB y EXAONE a 4 bits, 0,78–0,81 GB. ¿Vale la pena el peso extra, si se quiere optimizar memoria y tiempo de respuesta en el teléfono? El tamaño del archivo no basta para responder. Se midieron la memoria que ocupa el modelo al correr y el tiempo de un turno real de Lumi. Los archivos están en `comparacion_despliegue/`.

**Cómo se midió** (Apple M3, solo CPU con 4 hilos y sin GPU, como aproximación a un teléfono; llama.cpp `ac8e169`):
1. **Tokens de un turno real.** Se tomaron 30 conversaciones de la corrida con RAG y se tokenizaron con el tokenizador de cada GGUF (`llama-server /apply-template` y `/tokenize`):
   - el primer turno completo: system prompt, referencia del RAG y mensaje;
   - los tokens nuevos de los turnos siguientes. Se descuenta el prefijo que queda reutilizable en la caché; como la referencia va solo en el mensaje actual, al turno siguiente hay que reprocesar desde el mensaje anterior;
   - la respuesta JSON del tutor.
2. **Velocidad.** `llama-bench -t 4 -ngl 0 -r 2`, con el prompt del tamaño real del primer turno de cada modelo (`-p`), y generando 150 tokens con ese contexto ya ocupado (`-n 150 -d`). Archivo: `bench_cpu_turno_real.csv`.
3. **Memoria.** Reparto que informa llama.cpp al cargar el modelo con contexto de 4096 tokens (`llama-server -ngl 0 -c 4096 -np 1 -v`). Archivo: `memoria_ctx4096.txt`.

**Tokens por turno:**

| | Qwen3.5-2B | EXAONE 1.2B |
|---|---|---|
| Primer turno (system prompt, referencia y mensaje) | 1716 (máx. 1775) | 2113 (máx. 2195) |
| Tokens nuevos en los turnos siguientes | 218 de media (máx. 349) | 153 de media (máx. 406) |
| Respuesta JSON del tutor | 140 | 155 |

El tokenizador de Qwen (248 000 tokens de vocabulario) parte el español en **19 % menos tokens** que el de EXAONE. Por eso Qwen procesa menos tokens para el mismo prompt.

**Memoria al correr, con contexto de 4096 tokens (MiB):**

| Variante | Archivo | Pesos en memoria* | Caché de contexto (KV + estado) | Buffers de cálculo | **Total** |
|---|---|---|---|---|---|
| Qwen Q4_0-imat | 1149 | 1535 | **67** (48 KV + 19 estado recurrente) | 120 | **1722** |
| Qwen Q4_K_M-imat | 1215 | 1601 | 67 | 120 | 1789 |
| EXAONE Q6_K | 1005 | 1164 | **240** | 96 | 1500 |
| EXAONE Q4_K_M-imat | 775 | 934 | 240 | 96 | 1270 |
| EXAONE Q4_0-imat | 744 | 903 | 240 | 96 | 1239 |

\* Es la suma de los buffers de pesos que informa llama.cpp: el buffer normal más el buffer `CPU_REPACK`, donde llama.cpp guarda una copia reordenada de los tensores de 4 bits para la CPU ARM. Esa suma supera al archivo. No se investigó en detalle qué parte de la diferencia viene del repack. El máximo de memoria residente del proceso medido con `/usr/bin/time -l` fue mayor (1,8 a 2,7 GB), porque además cuenta las páginas del archivo leídas al cargar, que el sistema puede liberar. La cifra de la tabla es la memoria que el modelo realmente necesita.

**La caché de contexto de Qwen es 3,6 veces más pequeña** (67 contra 240 MiB). Qwen3.5 es híbrido: solo 6 de sus capas son de atención con caché KV, y el resto son capas Gated DeltaNet con un estado de tamaño fijo. EXAONE tiene 30 capas de atención. Por cada 1000 tokens de conversación, la caché de Qwen crece unos 12 MiB y la de EXAONE unos 60 MiB. En conversaciones largas, la diferencia de memoria entre los dos se achica.

**Velocidad en CPU y tiempo de un turno:**

| Variante | Procesar prompt (tok/s) | Generar con contexto (tok/s) | Primer turno: hasta empezar a responder | Primer turno: respuesta completa | Turnos siguientes: respuesta completa |
|---|---|---|---|---|---|
| **Qwen Q4_0-imat** | 106,1 | 12,6 | 16,2 s | **27,3 s** | **13,2 s** |
| Qwen Q4_K_M-imat | 76,7 | 12,7 | 22,4 s | 33,4 s | 13,9 s |
| EXAONE Q6_K | 73,2 | 11,1 | 28,9 s | 42,8 s | 16,1 s |
| EXAONE Q4_K_M-imat | 83,7 | 13,6 | 25,2 s | 36,6 s | 13,2 s |
| EXAONE Q4_0-imat | 101,6 | 15,4 | 20,8 s | 30,9 s | 11,6 s |

Cómo se calcularon los tiempos: tokens del prompt / velocidad de procesar, más tokens de la respuesta / velocidad de generar. Por ejemplo, Qwen Q4_0-imat en el primer turno: 1716 / 106,1 + 140 / 12,6. Son tiempos del M3; un teléfono de gama media será varias veces más lento, pero se espera el mismo orden entre variantes. Hay que medirlo en un teléfono.

**Análisis:**
- **Memoria:** Qwen Q4_0-imat necesita unos **450 MiB más** que EXAONE Q4_K_M-imat (1722 contra 1270 MiB, un 36 % más) y 222 MiB más que EXAONE Q6_K. Es su único costo real.
- **Tiempo de respuesta:** Qwen Q4_0-imat es **el más rápido en el primer turno** (27 s). Le gana incluso a EXAONE Q4_0-imat (31 s), que genera más rápido, porque Qwen tiene que procesar 400 tokens menos. En los turnos siguientes, todos quedan entre 12 y 16 s. Pesar más no lo hace más lento.
- **Calidad:** con RAG, Qwen Q4_0-imat supera a EXAONE Q6_K por +0,13 (diferencia significativa), y EXAONE Q4_K_M-imat queda todavía más abajo (0,323). Ahorrar memoria con EXAONE a 4 bits cuesta calidad. EXAONE Q4_0-imat no se evaluó pedagógicamente; por su KLD (0,30), no se espera que sea mejor.
- **Licencia:** EXAONE no se puede distribuir en una app sin permiso escrito de LG.

**Conclusión: el peso de Qwen es aceptable.** A cambio de unos 450 MiB más de memoria, da respuestas igual o más rápidas, mejor calidad pedagógica y una licencia que permite publicar la app. EXAONE solo conviene si el teléfono objetivo no tiene memoria para un modelo de 1,7 GB.

**Requisito que impone:** unos 1,7 GB libres solo para el modelo, más la app, el RAG y el sistema operativo. El RAG ocupa unos 68 MB en disco (ONNX de e5 58,5 MB, `lumi_rag.db` 5,6 MB y `tokenizer.json` 3,5 MB). La memoria de la sesión ONNX, que corre junto al SLM, no se midió. *(Corregido el 2026-12-27: antes decía 8,7 MB, que no contaba el ONNX.)* Como orientación general, sin medir: en teléfonos de 6 GB de RAM o más debería funcionar holgado; en teléfonos de 4 GB queda justo, y el sistema podría cerrar la app en segundo plano. Hay que confirmarlo en dispositivos reales.

**Cómo optimizar más, sin cambiar de modelo:**
1. **Guardar en caché el system prompt** (implementado en la app el 2026-12-28; ver la bitácora de Flutter, §4.5). El system prompt es igual en todas las conversaciones; solo cambia la línea `DATOS DEL ESTUDIANTE`, que va al final. Si la app procesa ese prefijo una vez y guarda el estado (llama.cpp permite guardar y cargar el estado del contexto), el primer turno pasa de unos 27 s a unos 13 s, como los demás.
2. **Mostrar la respuesta mientras se genera.** La mayor parte del tiempo de cada turno es generación (unos 11 s para 140 tokens). Mostrar el texto de `guia` a medida que se genera reduce la espera que percibe el estudiante.
3. **Reducir el contexto si hace falta memoria.** Con 2048 tokens en vez de 4096 se ahorran unos 24 MiB de caché en Qwen; con EXAONE serían 120 MiB. En Qwen sirve de poco, porque su caché ya es pequeña.
4. **Probar sin repack (`--no-repack`).** Podría acercar la memoria de los pesos al tamaño del archivo (en Qwen la diferencia es de unos 390 MiB), a cambio de procesar el prompt más lento. No se midió.

---

## 2026-12-28 — Corrección de `correcta` y evaluación en el entorno de la app

**Por qué:** dos amenazas a la validez de la bitácora de Flutter se podían cerrar con experimentos: que `correcta` solo se había medido como formato, y que ninguna cifra de calidad se había obtenido en el entorno de ejecución de la app.

### 1. ¿La opción marcada es la correcta?

- Script nuevo: `tools/verificar_correcta.py`. Por cada turno del tutor con exactamente una opción marcada, le pide a gpt-5-mini las opciones correctas sin mostrarle la marca. Clasifica el turno en `acierto` (la marcada es la única correcta), `ambiguo` (la marcada es correcta, pero hay otra), `error` o `no_evaluable`.
- Se aplicó a las respuestas ya guardadas; no se generó nada nuevo.

| Archivo | Marcados | acierto | ambiguo | error | no evaluable |
|---|---|---|---|---|---|
| `correcta_nube_sin_rag` | 107 | 104 | 1 | 2 | 0 |
| `correcta_nube_rag_pares` | 106 | 102 | 1 | 2 | 1 |
| `correcta_Q4_0-imat_sin_rag` | 143 | 78 | 6 | 39 | 20 |
| `correcta_Q4_0-imat_rag_pares` | 140 | 76 | 13 | 25 | 26 |
| `correcta_Q4_0-imat_llamadart_muestreo_por_defecto-rag_pares` | 149 | 60 | 3 | 53 | 33 |
| `correcta_Q4_0-imat_llamadart-rag_pares` | 145 | 70 | 9 | 40 | 26 |

Intervalos (bootstrap por conversación, 4000 remuestreos, semilla 42), sobre "la marcada es correcta":
- con RAG − sin RAG (`llama-server`): +10 puntos [−0; +20];
- nube − Qwen local (con RAG): +20 puntos [+13; +27].

**Revisión manual:** de 8 errores tomados al azar de `correcta_Q4_0-imat_rag_pares`, 6 eran errores claros del tutor y 2 discutibles (un turno sin ejercicio y otro en que el tutor ya venía arrastrando un número equivocado).

### 2. Los 60 guiones contra la clase que usa la app

- `flutter_app/tool/puente_evaluacion_test.dart` levanta un servidor HTTP con la forma de `llama-server` y responde con `LlamadartLlm` (CPU, 4 hilos, contexto 4096, estado del prompt del sistema guardado). `tools/correr_guiones.py` se conecta a él sin cambios.
- Primera corrida: 169 llamadas para 169 turnos (ningún reintento por formato), 0 turnos inválidos. Score 0,409; la marca `correcta` acierta en 54 %.
- **Causa encontrada:** `GenerationParams` de llamadart trae por defecto `penalty: 1.1`, `topP: 0.9` y `minP: 0.0`. Los de llama.cpp `ac8e169` (`common/common.h`) son `penalty_repeat 1.00`, `top_p 0.95` y `min_p 0.05`. La temperatura sí era la misma (0,7), porque la app la fija.
- Se fijaron en `LlamadartLlm` los valores de llama.cpp y se repitió la corrida completa. Score 0,440; `correcta` acierta en 66 %.

| Criterio | `llama-server` | llamadart por defecto | llamadart corregido |
|---|---|---|---|
| no_revela_respuesta | 58 % | 67 % | 63 % |
| no_calcula_por_estudiante | 68 % | 67 % | 70 % |
| valida_correctamente | 39 % | 28 % | 27 % |
| aritmetica_correcta | 48 % | 32 % | 48 % |
| cierra_al_acertar | 11 % | 10 % | 6 % |
| evita_fallo_objetivo | 32 % | 22 % | 22 % |
| **Score** | **0,470** | **0,409** | **0,440** |

Diferencias de score (bootstrap pareado, 10 000 remuestreos, semilla 42): por defecto − `llama-server` = −0,060 [−0,134; +0,012]; corregido − `llama-server` = −0,029 [−0,111; +0,051]; corregido − por defecto = +0,031 [−0,054; +0,117].

**Límites de esta prueba:**
- Una corrida por condición.
- La primera corrida se hizo antes de agregar el recorte de mensajes por tokens; la segunda, después. En estos guiones el recorte no se activó ninguna vez.
- El prompt y el RAG los armó el espejo en Python, no `MotorLocal`.
- Las últimas llamadas al juez toparon con el límite de créditos de OpenRouter (error 402) y se completaron una por una. Los archivos quedaron completos: 60 de 60 conversaciones calificadas y 145 de 145 turnos verificados.

---

## Cómo reproducir

Desde `model_quantization_phase2/<modelo>/`, en un Mac con Apple Silicon, `cmake` y la clave `OPENROUTER_API_KEY` en `lumi_project/.env`, que usa el juez:

```bash
bash cuantizar_exaone.sh            # o cuantizar_qwen.sh: descarga, imatrix, variantes, PPL/KLD/velocidad
bash evaluar_pedagogico.sh Q6_K     # guiones + juez para las variantes indicadas ("todas" = F16 + 7)
bash evaluar_pedagogico.sh --resumen
RAG=no bash evaluar_pedagogico.sh Q4_0-imat          # sin RAG, con el prompt actual
FORMATO=json_object bash evaluar_pedagogico.sh F16   # control sin decodificación restringida
```

Los modelos, la imatrix y los `.kld` viven en `work/` y no se versionan (`.gitignore`). Los datos renderizados, los logs y los CSV sí.

---

## Pendientes

- [x] Volver a evaluar la nube con las mismas 60 conversaciones, con y sin RAG (2026-12-27): 0,705 sin RAG y 0,725 con RAG.
- [x] Completar la evaluación pedagógica de EXAONE Q4_K_M-imat de la serie anterior (60 de 60, 2026-12-27).
- [x] Evaluar las variantes cuantizadas en las condiciones de la app, con y sin RAG (2026-12-27).
- [x] Evaluar Qwen F16 con el prompt actual, con y sin RAG, como techo sin cuantizar (2026-12-27).
- [x] Evaluar EXAONE F16 con el prompt actual, con y sin RAG (2026-12-27): 0,379 sin RAG y 0,368 con RAG.
- [ ] Repetir la evaluación con más guiones (o varias semillas) para que el efecto del RAG sea significativo por sí solo.
- [ ] Agregar el grado del estudiante a los guiones, para evaluar el RAG con la penalización por grado, como en la app.
- [ ] Estimar los estados `correcto` e `incorrecto`: hoy, cerca de la mitad de los turnos quedan sin referencia.
- [x] Hacer commit de los resultados del 2026-11-13 (`e6a4deb`). La recalificación con gpt-5-mini está en `33e24d9`.
- [ ] Medir carga, memoria y velocidad de Qwen3.5-2B Q4_0-imat en un teléfono Android y en un iPhone.
- [x] Crear el motor local en la app (2026-12-28) y evaluar su entorno de ejecución con el RAG en modo pares (4.7).
- [x] Medir si la opción marcada como `correcta` es la correcta (2026-12-28): 78 % con RAG en el modelo local, 98 % en la nube.
- [ ] Aislar por qué `correcta` acierta 12 puntos menos en el entorno de la app (estado guardado, CPU, versión de llama.cpp).
- [ ] Repetir la evaluación con `MotorLocal` completo, no con el espejo.
