# Documentación del proyecto — Clasificador de Calidad del Agua SIAPA (MLP)

Documentación sencilla para presentar el proyecto en clase o publicarlo en
GitHub. Explica, con párrafos cortos, qué se hizo, con qué herramientas y cómo
funciona la red neuronal.

---

## 1. Propósito del proyecto (en 3 líneas)

Predecir si una incidencia hídrica en el Área Metropolitana de Guadalajara debe
tratarse como **`1 = Alerta Prioritaria de Calidad`** (agua turbia, sedimentos o
exceso de cloro) o como **`0 = Atención Normal / Operativa`** (tandeo, fuga o
desabasto).

Para lograrlo se entrena un **Perceptrón Multicapa (MLP)** con datos reales del
SIAPA (2018–2026), ya validados y anonimizados.

El resultado permite anticipar qué tipo de atención requiere un reporte, lo que
ayuda a priorizar los casos de riesgo sanitario.

---

## 2. Herramientas utilizadas

- **Python**: el lenguaje de programación base, con el que se escribió todo.
- **SQLite en modo solo lectura**: la base de datos de donde se leyeron los datos
  ya limpios, sin modificar nada.
- **Pandas y NumPy**: sirvieron para organizar los datos en tablas y guardarlos
  como archivos `.CSV`.
- **Scikit-learn**: se usó para dividir los datos de forma estratificada (85 % /
  15 %) y para estandarizar las variables de entrada.
- **TensorFlow / Keras**: la librería con la que se construyó y entrenó la red
  neuronal (el modelo MLP).
- **Google Colab**: plataforma en la nube donde se ejecuta el notebook sin
  necesidad de instalar nada.
- **GitHub**: repositorio en línea para respaldar y compartir el código.

---

## 3. Mapa de archivos de la carpeta

- `preparar_dataset_mlp.py` — lee la base en modo solo lectura y genera los tres
  archivos `.CSV` con las variables tabulares anonimizadas.
- `datos/dataset_siapa_entrenamiento.csv` — 85 % de los datos (para entrenar y
  validar el modelo).
- `datos/dataset_siapa_prueba_no_vistos.csv` — 15 % separado, que la red nunca
  ve durante el entrenamiento y sirve para la evaluación final.
- `datos/dataset_siapa_completo.csv` — el 100 % de los registros.
- `Clasificador_Calidad_Agua_SIAPA_MLP.ipynb` — notebook con el entrenamiento,
  las gráficas y la evaluación del MLP.
- `requirements.txt` — lista de librerías necesarias.
- `.gitignore` — evita subir a GitHub bases de datos, PDFs, logs y archivos
  temporales.

---

## 4. ¿Qué red neuronal se entrenó y cómo funciona por dentro?

**¿Qué es un Perceptrón Multicapa (MLP)?**

Es una red neuronal formada por varias capas de "neuronas" conectadas entre sí.
Es ideal para trabajar con **tablas `.CSV`** (números en columnas), a diferencia
de las redes convolucionales, que se usan para **imágenes**.

**Flujo de datos paso a paso:**

1. **Capa de entrada** — recibe las variables numéricas ya estandarizadas: la
   fecha (mes codificado en círculo), la temporada de estiaje, el municipio
   (codificado con 0 y 1), si es zona crítica, el historial previo de reportes y
   los indicadores técnicos y presupuestales del SIAPA.

2. **Capas ocultas (`Dense` con `ReLU` + `Dropout`)** — combinan todas las
   variables para descubrir patrones no lineales. El `Dropout` "apaga" neuronas
   al azar en cada paso para que la red no memorice los datos de memoria (eso se
   llama *overfitting*).

3. **Capa de salida (`Dense(1)` con `Sigmoid`)** — entrega un número entre `0` y
   `1` que representa la probabilidad de que sea una *alerta de calidad*. Si el
   número es mayor a `0.5`, se clasifica como `1`.

4. **Entrenamiento (`Adam` + `binary_crossentropy` + `EarlyStopping`)** — en cada
   época la red compara su respuesta con la respuesta correcta, mide su error y
   ajusta sus "pesos" para equivocarse cada vez menos. El `EarlyStopping` detiene
   el entrenamiento automáticamente cuando la red deja de mejorar, evitando que
   se sobreajuste.

---

## 5. Paso a paso de cómo se construyó y validó

1. **Extracción anónima sin fuga de datos** — se leyó la base en modo solo
   lectura y se construyó una tabla con solo números (sin URLs, nombres ni texto
   crudo). El historial previo se calcula con datos *anteriores* a cada evento,
   para que la red no "vea el futuro".

2. **Separación 85 % / 15 %** — se dividió el conjunto de forma estratificada
   (respetando la proporción de cada clase) con semilla fija `random_state=42`.
   El 15 % queda **totalmente apartado** y la red no lo ve durante el
   entrenamiento.

3. **Estandarización con el conjunto de entrenamiento** — se ajustó el
   `StandardScaler` **solo** con los datos de entrenamiento y luego se aplicó al
   15 % de prueba, para no contaminar la evaluación.

4. **Entrenamiento y monitoreo** — se entrenó el MLP con `validation_split=0.18`
   y `EarlyStopping`, graficando las curvas de pérdida (*Loss*) y precisión
   (*Accuracy*) de entrenamiento contra validación para detectar sobreajuste.

5. **Evaluación final** — se probó la red ya entrenada con el 15 % de datos
   nuevos y se reportó la **tasa de acierto (Accuracy)**, la **tasa de error
   (Loss)**, el `classification_report` y la **matriz de confusión**.

---

## 6. Resultados finales del modelo

Tras el entrenamiento estándar del Perceptrón Multicapa (sin ponderación de
clases), la evaluación sobre el 15 % de datos que la red nunca vio arrojó:

| Métrica | Valor |
|---|---|
| **Accuracy** (tasa de acierto) | **72.91 %** |
| **AUC** (área bajo la curva ROC) | **0.6899** |

Estos son los resultados finales reportados para el proyecto: el modelo acierta
en casi 3 de cada 4 incidencias y muestra una capacidad de discriminación
razonable (AUC por encima de 0.5, el valor de una clasificación al azar), lo que
confirma que las variables tabulares construidas (temporales, espaciales,
históricas e institucionales del SIAPA) aportan señal útil para distinguir una
**alerta de calidad** de una **falla operativa**.
