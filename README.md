# 🛒 Detección y seguimiento de productos con YOLO

**De una foto de productos a un video con detecciones e identificadores.** Construimos un dataset propio, adaptamos YOLOv8 y exploramos el seguimiento de objetos para una escena que simula una cinta de compras.

[Ver notebook](deteccion_de_productos.ipynb) · [Ver video con tracking](runs/tracking_video/video%20cinta_tracking.mp4) · [Descargar pesos](runs/feature_extraction-2/weights/best.pt)

## Demo visual

[![Predicciones del detector con bounding boxes, clases y confianza](assets/detecciones_test.jpg)](runs/tracking_video/video%20cinta_tracking.mp4)

*Ejemplos de predicciones sobre imágenes de test, con sus bounding boxes, clase y confianza. La imagen conserva las salidas del modelo, incluidos posibles errores; no es una anotación manual.*

**[Ver el video completo con tracking](runs/tracking_video/video%20cinta_tracking.mp4)** para observar cómo cambian las detecciones y los ID entre fotogramas.

## Qué hicimos

- Fotografías y anotaciones de siete presentaciones de productos con Roboflow.
- Preparación en formato YOLO, revisión de clases y aumento de datos solo en entrenamiento.
- Comparación de **Feature Extraction** y **Full Fine-Tuning** desde `yolov8n.pt`.
- Evaluación espacial en test y análisis de productos omitidos o confundidos.
- Tracking con **ByteTrack**, revisión de la duración de los rastros y cambios de clase por ID.

**Clases:** Fideos Lucchetti, Fideos Matarazzo, Gallo Doble Carolina, Gallo Integral, Gallo Oro, Monster blanca y Monster negra.

## Resultados guardados

Ambos enfoques se entrenaron durante 20 épocas. La comparación en **validación** fue:

| Enfoque | Precisión | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|
| Feature Extraction | 0,397 | 0,564 | 0,435 | 0,283 |
| Full Fine-Tuning | **0,788** | **0,610** | **0,732** | **0,567** |

El modelo elegido obtuvo en **test, sobre 31 imágenes y 52 objetos**, precisión **0,881**, recall **0,853**, mAP@0.5 **0,920** y mAP@0.5:0.95 **0,777**. Son mediciones del dataset propio; el conjunto de evaluación es pequeño.

En el video se procesaron **375 fotogramas** y se observaron 12 ID, con 3 rastros de menos de cinco fotogramas y 4 ID asociados a más de una clase. Estos resultados muestran que todavía hay fragmentación e inconsistencias: el número de ID no equivale a un conteo correcto de productos ni garantiza evitar cobros duplicados.

## Cómo explorarlo

1. Abrir el notebook para ver dataset, entrenamientos y resultados.
2. Ver el video anotado para observar detecciones y rastros.
3. Revisar las métricas por clase: el promedio general no describe todos los productos por igual.

## Dataset en Roboflow

**[Abrir «Productos en cinta» en Roboflow](https://app.roboflow.com/lourdess-workspace-n1loi/productos-en-cinta/browse?queryText=&pageSize=100&startingIndex=0&browseQuery=true)**

Las fotografías y etiquetas completas se mantienen en Roboflow. GitHub contiene el código, los pesos y las muestras de resultados; el dataset descargado se guarda localmente en `dataset_rf/`, carpeta excluida por `.gitignore`.

| Dato para reproducir la descarga | Valor |
|---|---|
| Workspace | `lourdess-workspace-n1loi` |
| Proyecto | `productos-en-cinta` |
| Versión usada en el notebook | **2** |
| Formato de exportación | **YOLOv8** |
| Carpeta local | `dataset_rf/` |

El enlace corresponde al workspace de Roboflow: iniciar sesión y contar con acceso al proyecto si la plataforma lo solicita. Compartir este enlace no cambia los permisos del dataset.

Para reproducir el trabajo, seleccionar la versión 2 y exportar en formato YOLOv8, o usar la celda de descarga del notebook. Esa celda solicita una clave de Roboflow con acceso y reutiliza la carpeta local si ya existe `dataset_rf/data.yaml`. La clave se introduce al ejecutar; no debe incluirse en el README ni en archivos versionados.

## Cómo ejecutarlo

Clonar el repositorio y abrir `deteccion_de_productos.ipynb` en Jupyter, VS Code o Colab. Ejecutar las celdas en orden. La primera instala las dependencias; para entrenar se recomienda GPU.

Para evaluar o hacer tracking sin reentrenar, ejecutar las celdas de preparación del entorno y configuración de rutas, disponer del dataset para las métricas y cargar el peso publicado. El archivo se conserva en `runs/feature_extraction-2/weights/best.pt`; el notebook comprueba en sus metadatos que corresponde a Full Fine-Tuning.

## Tecnologías y alcance

Python, Ultralytics YOLOv8, Roboflow, ByteTrack, PyTorch, Matplotlib y Pillow.

Proyecto académico desarrollado en equipo, con participación de Lourdes Moreira. La comparación también cambia la tasa de aprendizaje, por lo que la mejora no puede atribuirse únicamente al descongelamiento de capas. El análisis cualitativo y la evaluación con videos más variados son parte de la continuación del trabajo.
