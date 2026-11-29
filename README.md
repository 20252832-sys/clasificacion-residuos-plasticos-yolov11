# Clasificación Automática de Residuos Plásticos mediante YOLOv11 (ODS 12)

Prototipo de visión por computadora en tiempo real desarrollado para el curso de **Inteligencia Artificial Aplicada** (Universidad de Lima). El sistema detecta y clasifica cuatro categorías de residuos plásticos (`bolsas`, `botellas`, `contenedores` y `envolturas`) mediante aprendizaje profundo.

## Ficha Técnica del Modelo
- **Arquitectura:** YOLOv11s (`ultralytics`)
- **Dataset:** 1,991 imágenes (1,394 entrenamiento, 398 validación, 199 prueba) anotadas en Roboflow
- **Entrenamiento:** Google Colab (GPU NVIDIA Tesla T4), resolución `640x640` px, 15 épocas, optimizador AdamW
- **Rendimiento en prueba:** Precisión `83.79%` | Recall `74.05%` | F1-Score `78.62%` | mAP50 `81.50%`
- **Velocidad de inferencia:** `17.5 ms` por fotograma (>50 FPS)

## Estructura del Repositorio
- `Entrenamiento_YOLOv11_Plasticos.ipynb`: Cuaderno de Google Colab para descarga del dataset, entrenamiento y evaluación.
- `best.pt`: Pesos optimizados del modelo YOLOv11s entrenado.
- `camara.py`: Script en Python para inferencia en tiempo real mediante OpenCV y cámara web / DroidCam.

## Instrucciones de Instalación y Ejecución

1. **Clonar o descargar este repositorio** y colocar `best.pt` y `camara.py` en la misma carpeta local.
2. **Instalar las dependencias requeridas:**
   ```bash
   pip install ultralytics opencv-python
