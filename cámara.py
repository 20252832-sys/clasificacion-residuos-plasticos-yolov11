import cv2
from ultralytics import YOLO

# Cargar el modelo entrenado (debe estar en la misma carpeta que este script)
model = YOLO("best.pt")

# Conectar a la cámara del celular vía Wi-Fi (DroidCam)
# Si usas la cámara web integrada de la laptop, reemplaza la URL por 0: cv2.VideoCapture(0)
cap = cv2.VideoCapture("http://TU_IP_CELULAR:4747/video")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Umbral de confianza en 0.25 para capturar detecciones en tiempo real
    results = model(frame, conf=0.25)

    # Imprimir en consola las clases detectadas y su nivel de confianza
    for r in results:
        if len(r.boxes) > 0:
            print(f"¡Objeto detectado! Clases: {r.boxes.cls.tolist()} Confianza: {r.boxes.conf.tolist()}")

    annotated_frame = results[0].plot()
    cv2.imshow("YOLO Inference", annotated_frame)

    # Salir al presionar la tecla ESC (27) o al cerrar la ventana
    key = cv2.waitKey(1) & 0xFF
    if key == 27 or cv2.getWindowProperty("YOLO Inference", cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()
cv2.destroyAllWindows()