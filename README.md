# Clasificador de Calidad del Agua SIAPA — Red Neuronal MLP

Proyecto final de **Redes Neuronales Profundas**: un **Perceptrón Multicapa
(MLP)** que predice si una incidencia hídrica en el Área Metropolitana de
Guadalajara es una **alerta prioritaria de calidad** (agua turbia, sedimentos,
exceso de cloro) o una **falla operativa estándar** (tandeo, fuga, desabasto).

Los datos provienen del análisis institucional y hemerográfico del SIAPA
(2018–2026), ya depurados y **anonimizados** (sin URLs, sin nombres propios, sin
texto crudo ni datos personales).

## Objetivo del modelo

Clasificar en dos clases (`alerta_calidad`):

| Etiqueta | Significado |
|---|---|
| `1` | Alerta prioritaria de calidad (agua turbia, sedimentos, olor/cloro). |
| `0` | Atención normal / operativa (tandeo, fuga, desabasto, quejas). |

## Estructura de la carpeta

```
redes neuronales/
├── preparar_dataset_mlp.py            # Genera los CSV a partir de la base (solo lectura)
├── Clasificador_Calidad_Agua_SIAPA_MLP.ipynb   # Notebook de entrenamiento y evaluación
├── datos/
│   ├── dataset_siapa_entrenamiento.csv         # 85 % (entrenar + validar)
│   ├── dataset_siapa_prueba_no_vistos.csv      # 15 % (evaluación final)
│   └── dataset_siapa_completo.csv              # 100 %
├── requirements.txt
├── .gitignore
└── DOCUMENTACION_PROYECTO_MLP.md
```

## Diccionario de columnas de los CSV

| Columna | Tipo | Descripción |
|---|---|---|
| `anio` | numérico | Año de la incidencia (2018–2026). |
| `mes` | numérico | Mes (1–12). |
| `sin_mes` / `cos_mes` | numérico | Mes codificado de forma cíclica (evita el salto enero↔diciembre). |
| `es_estiaje` | 0/1 | 1 si el mes está en la temporada de estiaje (febrero–mayo). |
| `mun_guadalajara` … `mun_otros` | 0/1 | One-hot del municipio (Guadalajara, Zapopan, Tlaquepaque, Tonalá, Tlajomulco u otros). |
| `es_zona_critica` | 0/1 | 1 si la colonia es recurrente crítica (Miravalle, Las Pintas). |
| `reportes_previos_municipio` | numérico | Conteo acumulado de reportes previos en ese municipio (histórico sin fuga de datos). |
| `menc_potabilizacion_anio` | numérico | Menciones técnicas internas de potabilización/químicos en el año. |
| `menc_calidad_normativa_anio` | numérico | Menciones técnicas internas de calidad/normativa en el año. |
| `indice_modificacion_presupuestal` | numérico | Presupuesto modificado / aprobado del SIAPA en el año. |
| `alerta_calidad` | 0/1 | **Variable objetivo**: 1 = alerta de calidad, 0 = operativa. |

## Cómo ejecutar

**1. Generar los datos (opcional, solo si tienes la base local):**

```bash
python3 preparar_dataset_mlp.py
```

**2. Entrenar la red (Google Colab):**

1. Abre [colab.research.google.com](https://colab.research.google.com).
2. Sube `Clasificador_Calidad_Agua_SIAPA_MLP.ipynb`.
3. Ejecuta las celdas en orden. Cuando se pida, sube
   `dataset_siapa_entrenamiento.csv` y `dataset_siapa_prueba_no_vistos.csv`.

El notebook: estandariza los datos, entrena el MLP (64→32 neuronas con Dropout),
grafica Loss/Accuracy y evalúa sobre el 15 % de datos que la red nunca vio,
mostrando Accuracy, Loss, `classification_report` y matriz de confusión.

> **Privacidad:** este repositorio NO incluye la base `.db`, PDFs, logs ni textos
> crudos. Los CSV solo contienen variables numéricas y categóricas anonimizadas.
