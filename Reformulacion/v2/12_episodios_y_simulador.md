# Módulo 12 — Episodios y simulador de paso del tiempo (NUEVO en v2)

**Función:** definir la **unidad de aprendizaje** de los expertos (el *episodio*) y el **simulador** que reproduce el paso del tiempo día a día, para que un experto aprenda y se evalúe como lo haría un trader: formula una estructura, toma una decisión, espera, ajusta y ve el resultado, sin conocer el futuro.

---

## 1. ¿El escenario está "encapsulado"? Regla del corte causal

La estructura sí; la evaluación no. Todo se rige por un **corte causal en el instante de decisión *t***:

| Dato | ¿Lo puede usar el experto? |
|---|---|
| La **ventana del escenario** y su estructura matemática (líneas de soporte/resistencia, pivotes, compresión) | **Sí** — es el insumo con el que formula la técnica |
| Historia previa a la ventana, ya existente en *t* (p. ej. 200 días para la media larga) | **Sí** |
| Otras monedas en la misma fecha *t* (p. ej. BTC) | **Sí** |
| **Estadísticas de resultados del clúster/escenario** (qué pasó después en casos parecidos) | **No en la formulación**: es justo lo que luego se evalúa. Solo entra por el orquestador o como variante experimental comparada (ablación) |
| Cualquier dato posterior a *t* | **No**. Solo llega por el replay, un día a la vez |

> Corrección respecto a v1: los expertos siguen siendo independientes de los **resultados** de los escenarios, pero **sí ven la estructura de la ventana**. Esa es la materia prima de la técnica (p. ej. las dos líneas del triángulo).

---

## 2. El episodio: unidad de aprendizaje

Cuatro fases:

| Fase | Qué ocurre |
|---|---|
| **1. Formación** | El experto recibe la ventana (30/60/120 velas según el horizonte) y dibuja la estructura de su técnica |
| **2. Plan** | Emite un **plan condicional completo** (ver §3) |
| **3. Replay** | El simulador revela **un día por vez**. En cada día el experto puede: mantener, revisar el plan con información nueva *ya confirmada*, cerrar, o seguir esperando |
| **4. Resultado** | Ganancia o pérdida en **múltiplos de riesgo (R)** tras costos, más tiempo hasta resolverse, excursión máxima favorable/adversa |

La evaluación ocurre **fuera de la ventana de formación**: el experto no se califica con los mismos datos con los que dibujó la estructura.

---

## 3. El plan condicional

Un plan define qué hacer ante cada desenlace posible. Ejemplo con la técnica del **triángulo** (dos líneas):

```yaml
episodio_id: ep_000231
activo: SOL/USDT
experto: breakout
tecnica: triangulo_simetrico
fecha_decision: 2023-04-12      # cierre de t
horizonte: 14
estructura:
  linea_superior: {pendiente: -0.8%/dia, nivel_hoy: 112.0}
  linea_inferior: {pendiente: +0.3%/dia, nivel_hoy: 96.0}
entrada: {tipo: apertura_siguiente, direccion: largo}   # entra en la apertura de t+1
invalidacion: cierre bajo linea_inferior (stop)          # pérdida = 1R
objetivo: {zona: linea_superior_proyectada, R_esperado: 3.0}
si_rompe_superior: mantener con trailing 1.5*ATR | salir | tomar_50%   # regla fija del playbook
si_rompe_inferior: salir (pérdida)
tiempo_maximo: 14 dias
probabilidad_exito: 0.34   # calibrada
```

Lógica de decisión (tu ejemplo "entra porque la pérdida es menor que el beneficio posible"): el experto entra solo si su probabilidad calibrada de éxito supera el **punto de equilibrio**:

$$ E[R]=p\,R-(1-p)-c>0 \;\Longrightarrow\; p^*=\frac{1+c}{R+1} $$

donde *R* = beneficio potencial / pérdida potencial y *c* = costos expresados en R. Con R = 3 y c = 0.05, basta p ≈ 26 %; con R = 1 hace falta más de 50 %. Esto evita decidir solo por la dirección esperada.

**Cantidades:** al inicio el riesgo es **fijo (1R por operación)**; el tamaño de posición lo trata después el orquestador (módulo 06), para no mezclar dos aprendizajes a la vez.

---

## 4. Reglas del replay (paso del tiempo)

1. **Un día a la vez.** El simulador entrega la vela *t+k* solo cuando el experto ha actuado sobre *t+k−1*.
2. **"Pedir un día más":** el experto puede esperar, pero con **tope = horizonte del episodio** (7, 14, 30 o 90 días). Esperar tiene costo: capital inmovilizado y plan que envejece (se penaliza en el aprendizaje). Al llegar al tope, el episodio se cierra o el plan se anula.
3. **Sin redibujar con hindsight.** Las líneas dibujadas en *t* no se modifican retroactivamente. Una **revisión** solo puede usar pivotes ya confirmados y queda **registrada con su fecha**.
4. **Orden dentro de una vela diaria.** Si una misma vela toca stop y objetivo, no se sabe cuál ocurrió primero. **Regla inicial: caso peor** (se asume el stop). Más adelante se resuelve con velas de 4H.
5. **Ejecución realista.** Entrada en la **apertura de *t+1***, con comisiones, *spread* y deslizamiento. Un stop en una caída brusca puede ejecutarse peor que el nivel exacto (*gap/slippage*).
6. **No solapar episodios** del mismo experto en el mismo activo mientras haya uno abierto (para que los episodios evaluados sean independientes). En el entrenamiento, los candidatos solapados se ponderan por 1/solapamiento.
7. **Censura al final de los datos:** un episodio cercano al último día solo se evalúa a los horizontes ya completados; no se rellena el resto.

### Bucle del simulador (pseudocódigo)

```
para cada fecha_decision t (por evento del playbook, no todos los días):
    ventana = datos[t-W+1 : t]                       # corte causal
    plan = experto.formular_plan(ventana, contexto_t)
    registrar_candidato(plan)                        # también si se abstiene
    si plan.abstiene: continuar
    estado = abrir(plan, apertura[t+1])
    para k en 1..H_max:
        vela = datos[t+k]                            # el simulador revela UN día
        resolver_intravela(vela, estado)             # caso peor
        si estado.cerrado: romper
        accion = experto.actuar(datos[..t+k], estado)# mantener | revisar | cerrar | esperar
        aplicar(accion)
    si estado.abierto: cerrar_por_tiempo()
    resultado_R = calcular_R(estado, costos)
    diario.registrar(episodio, plan, revisiones, resultado_R, MAE, MFE, motivo)
```

---

## 5. Contrafactuales: aprender también de lo que no se operó

Si el experto solo aprende de lo que opera, nunca ve los casos que descartó (sesgo de selección). Como el replay es determinista, se calcula el resultado hipotético de **todos los candidatos** (operados o no) y se guardan etiquetados. El experto aprende "qué habría pasado" con cada plan y la abstención se evalúa contra ese resultado.

---

## 6. Cómo aprende (tres etapas)

| Etapa | Método | Qué aprende |
|---|---|---|
| **1** | **Supervisado** sobre planes fijos evaluados por replay | Calidad de cada evento y probabilidad de éxito calibrada |
| **2** | Se añade la decisión de **esperar / actuar / cerrar** con etiquetas calculadas en retrospectiva (¿convenía hoy o esperar *k* días?) | Gestión del tiempo y revisión del plan |
| **3** | **Refuerzo offline** (solo si la etapa 2 demuestra que ayuda) | Política completa de gestión |

Con unos cientos o miles de episodios, el refuerzo directo suele sobreajustarse: por eso se empieza supervisado y se añade complejidad solo si mejora fuera de muestra.

---

## 7. Resultado y métricas del episodio

- **R realizado** (tras costos), **R potencial** (MFE) y **R adverso máximo** (MAE).
- Días hasta resolverse; motivo de cierre (objetivo, stop, tiempo, revisión).
- **Expectativa por experto/escenario/horizonte**: $\overline{R}$, hit-rate, profit factor, calibración de `probabilidad_exito`.
- Se reportan siempre con intervalo de confianza (bootstrap por bloques de fecha).

---

## 8. Relación con otros módulos

| Módulo | Relación |
|---|---|
| 05 Expertos | Formulan planes y actúan en el replay |
| 06 Orquestador | Se entrena con salidas **fuera de muestra** de los episodios; simula inversión para calibrar umbrales |
| 08/13 Validación | Los episodios respetan purga y particiones por fecha (módulo 13) |
| 09 Riesgo/Visualización | Dibuja plan, invalidación, objetivo y revisiones sobre el gráfico |
| 14 Diario | Cada episodio se archiva como caso real indexado |

## Estado de implementación

`src/simulator/episode_engine.py` ejecuta la entrada en la apertura siguiente, revisa velas diarias en orden, resuelve stop y objetivo tocados en la misma vela a favor del peor caso, contempla gaps, costos explícitos y censura episodios incompletos o afectados por velas imputadas. Registra candidatos no ejecutables y el resultado contrafactual de los planes disparados en R, MAE, MFE, duración y motivo de cierre. Una política diaria opcional recibe únicamente el historial disponible hasta ese día y puede mantener, cerrar o revisar niveles para el día siguiente.

Los costos no tienen valores implícitos: `build_v2_episodes.py` exige comisión, spread y deslizamiento por lado. El replay actual usa barras diarias; la resolución con barras 4H y una política aprendida de revisión/espera siguen pendientes. Los playbooks existentes producen planes fijos; setup sin disparador queda registrado, pero no se simula como una entrada hipotética.
