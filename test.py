#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import time
import argparse
from pathlib import Path

import cv2
import numpy as np
from picamera2 import Picamera2, Preview

# ---- Solo tflite_runtime ----
try:
    from tflite_runtime.interpreter import Interpreter  # Solo tflite_runtime (más ligero en Raspberry Pi)
except Exception as e:
    raise RuntimeError("No se encontró tflite_runtime. Instala tflite_runtime en Raspberry Pi.") from e


def load_labels(class_names_arg: str | None, num_outputs: int):
    """
    Devuelve la lista de nombres de clase.
    Si class_names_arg es ruta a .txt, lee una por línea.
    Si es una lista separada por comas, la usa tal cual.
    Si es None, usa un placeholder de largo num_outputs.
    """
    if class_names_arg:
        p = Path(class_names_arg)
        if p.exists() and p.is_file():
            classes = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        else:
            # permitir "Enojado,Feliz,Triste" por CLI
            classes = [s.strip() for s in class_names_arg.split(",") if s.strip()]
    else:
        classes = [f"class_{i}" for i in range(num_outputs)]

    # Ajustar tamaño a num_outputs para evitar index errors
    if len(classes) < num_outputs:
        classes += [f"class_{i}" for i in range(len(classes), num_outputs)]
    elif len(classes) > num_outputs:
        classes = classes[:num_outputs]

    return classes


def get_roi_from_face(frame_bgr, face_cascade_path: Path | None):
    """
    Si existe el cascade, devuelve (roi_bgr, (x,y,w,h)),
    si no hay detección, devuelve (None, None).
    """
    if not face_cascade_path or not face_cascade_path.exists():
        return None, None

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(str(face_cascade_path))

    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return None, None

    # Elegir el rostro más grande (mayor área)
    x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
    roi = frame_bgr[y:y + h, x:x + w]
    return roi, (x, y, w, h)


def preprocess_bgr(img_bgr, target_size=(224, 224)):
    """
    - BGR -> escala de grises (1 canal)
    - resize
    - float32 / 255.0
    - expand dims
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)  # Convertir a escala de grises (1 canal)
    gray = cv2.resize(gray, target_size, interpolation=cv2.INTER_AREA)  # Redimensionar
    x = gray.astype(np.float32) / 255.0  # Normalizar
    x = np.expand_dims(x, axis=-1)  # Expandir dimensiones para que sea (1, H, W, 1)
    x = np.expand_dims(x, axis=0)  # Añadir la dimensión del batch (1, H, W, 1)
    return x


def draw_label(frame, text, org=(10, 30)):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser("Clasificación de emociones en vivo con TFLite + OpenCV")
    ap.add_argument("--model", type=str, default="emotions.tflite", help="Ruta al modelo TFLite")
    ap.add_argument("--labels", type=str, default="Enojado,Disgustado,Miedo,Feliz,Neutral,Triste,Sorprendido", help="Etiquetas de clases en orden")
    ap.add_argument("--width", type=int, default=1500, help="Ancho captura")
    ap.add_argument("--height", type=int, default=1500, help="Alto captura")
    ap.add_argument("--fps", type=int, default=60, help="FPS deseados")
    ap.add_argument("--no-face", action="store_true", help="No usar Haar cascade; clasificar frame completo")
    ap.add_argument("--cascade", type=str, default="haarcascade_frontalface_default.xml",
                    help="Ruta al Haar cascade (si existe, se usa)")
    ap.add_argument("--threshold", type=float, default=0.70, help="Umbral de confianza para mostrar etiqueta")
    args = ap.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"No se encontró el modelo: {model_path}")

    # ---- Cargar intérprete TFLite ----
    interpreter = Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    input_det = interpreter.get_input_details()
    output_det = interpreter.get_output_details()

    in_idx = input_det[0]["index"]
    out_idx = output_det[0]["index"]
    input_shape = input_det[0]["shape"]  # [1, H, W, 1]
    H, W = int(input_shape[1]), int(input_shape[2])

    # Inferir número de clases a partir de la salida
    dummy = np.zeros((1, H, W, 1), dtype=np.float32)  # Forma (1, H, W, 1) para imágenes en escala de grises
    interpreter.set_tensor(in_idx, dummy)
    interpreter.invoke()
    out = interpreter.get_tensor(out_idx)
    num_classes = out.shape[-1]

    # Cargar etiquetas
    class_names = load_labels(args.labels, num_classes)
    if len(class_names) != num_classes:
        print(f"[AVISO] num_classes={num_classes} pero len(class_names)={len(class_names)}; ajustando.")

    # ---- Configurar Picamera2 ----
    picam2 = Picamera2()
    picam2.configure(picam2.create_preview_configuration())
    picam2.start()

    print("Presiona 'q' para salir.")
    prev_t = time.time()
    fps = 0.0

    while True:
        # Capturar frame con Picamera2
        frame = picam2.capture_array()

        # ROI de cara si hay cascade y detección
        roi_bgr, face_rect = (None, None)
        if not args.no_face:
            if Path(args.cascade).exists():
                roi_bgr, face_rect = get_roi_from_face(frame, Path(args.cascade))

        crop = roi_bgr if roi_bgr is not None else frame
        x = preprocess_bgr(crop, (W, H))

        interpreter.set_tensor(in_idx, x)
        interpreter.invoke()
        probs = interpreter.get_tensor(out_idx)[0]  # softmax del modelo
        cls_id = int(np.argmax(probs))
        conf = float(probs[cls_id])

        # Dibujo
        if face_rect is not None:
            x0, y0, w, h = face_rect
            cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + h), (0, 255, 255), 2)

        label = f"{class_names[cls_id]}: {conf:.2f}"
        if conf >= args.threshold:
            draw_label(frame, label, (10, 30))
        else:
            draw_label(frame, f"(baja conf) {label}", (10, 30))

        # FPS
        now = time.time()
        dt = now - prev_t
        prev_t = now
        fps = 0.9 * fps + 0.1 * (1.0 / dt if dt > 0 else 0.0)
        draw_label(frame, f"FPS: {fps:.1f}", (10, 60))

        cv2.imshow("Emotion (TFLite)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    picam2.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()