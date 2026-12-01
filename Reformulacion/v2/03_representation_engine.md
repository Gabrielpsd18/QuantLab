# Módulo 03 — Market Representation Engine

**Función:** convertir una ventana de mercado en un vector compacto que describa su **estructura**.

## Entrada

Ventana **por escala** (v2): **30 velas** para el horizonte de 7 d, **60** para 14 y 30 d y **120** para 90 d:

$$ X_t^{(W)} = [x_{t-W+1}, x_{t-W+2}, \dots, x_t], \qquad W \in \{30,60,120\} $$

Cada $x_i$ contiene las variables normalizadas del módulo 02.

**Escalas:** cada escala tiene su propio embedding y su propia biblioteca de escenarios, porque un escenario de 30 velas y uno de 120 no son el mismo objeto. Se puede compartir el encoder entre escalas con cabezas específicas y compararlo con encoders independientes.

La asignación implementada es 7 d → 30 velas, 14/30 d → 60 y 90 d → 120. Los autoencoders se entrenan de forma independiente por escala; la comparación con encoder compartido queda como experimento posterior.

## Componentes

### A. CNN 1D / TCN — patrones locales
Aprende impulsos, retrocesos, compresiones, cambios de momentum y secuencias de volatilidad.

### B. Autoencoder temporal — representación latente

$$ X_t \xrightarrow{Encoder} z_t \xrightarrow{Decoder} \hat{X}_t $$

- $z_t$ (p. ej. 16–64 dimensiones) es la "huella matemática" de la estructura.
- Se entrena minimizando el error de reconstrucción. **Sin etiquetas.**

### C. (Fase posterior) Aprendizaje contrastivo
Enseñar que ventanas estructuralmente semejantes (aunque sean de activos distintos) deben tener embeddings próximos. Útil para la generalización entre monedas.

### D. (Experimental) LSTM/GRU y Transformer
- LSTM/GRU: estudiar cómo evoluciona un escenario y cuánto lleva desarrollándose.
- Transformer temporal: solo tras tener una línea base sólida (riesgo alto de sobreajuste con pocos datos).

## Qué se espera del embedding

- Ventanas parecidas visualmente → vectores cercanos, **independientemente del activo**.
- El embedding **no debe codificar el precio nominal ni el activo**; comprobarlo con una prueba: ¿se puede predecir el activo a partir de $z_t$? Si es muy fácil, hay fuga de identidad.

## Validación del módulo (antes de pasar al 04)

- Error de reconstrucción en validación/test y en activos no vistos.
- Visualización UMAP/t-SNE del espacio latente coloreado por activo, volatilidad y tendencia.
- Vecinos más cercanos: inspección visual de que realmente se parecen.
- Estabilidad entre semillas aleatorias y entre reentrenamientos.

## Riesgos

- El autoencoder aprende lo fácil (nivel de volatilidad) y no la forma. Mitigar con normalización por ventana y pérdidas auxiliares.
- Sobreajuste con pocos datos: usar *dropout*, *weight decay*, aumentos (ruido, escalado) y parada temprana.

## Estado de implementación

`scripts/train_representation_engine.py` admite las tres escalas y los argumentos `--fold-id`, `--train-end-date` y `--validation-end-date`; guarda scaler, checkpoint, embeddings e informe por pliegue y escala. El constructor de ventanas descarta activos sin al menos `200 + W` días de historia y ajusta la normalización solo con train. La selección usa validation; las pérdidas de test temporal y reserva quedan diferidas para no consumir el test final. Los artefactos nuevos deben generarse ejecutando cada pliegue explícitamente; los embeddings existentes siguen siendo históricos.
