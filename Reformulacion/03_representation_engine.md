# Módulo 03 — Market Representation Engine

**Función:** convertir una ventana de mercado en un vector compacto que describa su **estructura**.

## Entrada

Ventana de 60 sesiones (hiperparámetro a probar: 30/60/90):

$$ X_t = [x_{t-59}, x_{t-58}, \dots, x_t] $$

Cada $x_i$ contiene las variables normalizadas del módulo 02.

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
