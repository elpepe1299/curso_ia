#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import time
import argparse
from pathlib import Path

import cv2
import numpy as np

# ---- Solo tflite_runtime ----
try:
    from tflite_runtime.interpreter import Interpreter  # Solo tflite_runtime (más ligero en Raspberry Pi)
except Exception as e:
    raise RuntimeError("No se encontró tflite_runtime. Instala tflite_runtime en Raspberry Pi.") from e


def load_labels(class_names_arg: str | None, num_outputs: int):
    if class_names_arg:
        p = Path(class_names_arg)
        if p.exists() and p.is_file():
            classes = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        else:
            classes = [s.strip() for s in class_names_arg.split(",") if s.strip()]
    else:
        classes = [f"class_{i}" for i in range(num_outputs)]

    if len(classes) < num_outputs:
        classes += [f"class_{i}" for i in range(len(classes), num_outputs)]
    elif len(classes) > num_outputs:
        classes = classes[:num_outputs]

    return classes


def get_roi_from_face(frame_bgr, face_cascade_path: Path | None):
    if not face_cascade_path or not face_cascade_path.exists():
        return None, None

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(str(face_cascade_path))
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return None, None

    x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
    roi = frame_bgr[y:y + h, x:x + w]
    return roi, (x, y, w, h)


def preprocess_bgr(img_bgr, target_size=(224, 224)):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, target_size, interpolation=cv2.INTER_AREA)
    x = gray.astype(np.float32) / 255.0
    x = np.expand_dims(x, axis=-1)
    x = np.expand_dims(x, axis=0)
    return x


def draw_label(frame, text, org=(10, 30)):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser("Clasificación de emociones en imágenes con TFLite + OpenCV")
    ap.add_argument("--model", type=str, default="emotions.tflite", help="Ruta al modelo TFLite")
    ap.add_argument("--labels", type=str, default="Enojado,Disgustado,Miedo,Feliz,Neutral,Triste,Sorprendido",
                    help="Etiquetas de clases en orden")
    ap.add_argument("--cascade", type=str, default="haarcascade_frontalface_default.xml",
                    help="Ruta al Haar cascade (si existe, se usa)")
    ap.add_argument("--threshold", type=float, default=0.70, help="Umbral de confianza para mostrar etiqueta")
    ap.add_argument("--no-face", action="store_true", help="No usar Haar cascade; clasificar imagen completa")
    ap.add_argument("--show", action="store_true", help="Mostrar imágenes con resultado (requiere entorno gráfico)")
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
    input_shape = input_det[0]["shape"]
    H, W = int(input_shape[1]), int(input_shape[2])

    dummy = np.zeros((1, H, W, 1), dtype=np.float32)
    interpreter.set_tensor(in_idx, dummy)
    interpreter.invoke()
    out = interpreter.get_tensor(out_idx)
    num_classes = out.shape[-1]

    class_names = load_labels(args.labels, num_classes)

    # ---- Procesar imágenes en la carpeta actual ----
    image_extensions = [".jpg", ".jpeg"]
    image_files = [f for f in os.listdir(".") if Path(f).suffix.lower() in image_extensions]

    if not image_files:
        print("No se encontraron imágenes .jpg o .jpeg en la carpeta actual.")
        return

    print(f"Procesando {len(image_files)} imágenes...\n")

    for img_name in image_files:
        frame = cv2.imread(img_name)
        if frame is None:
            print(f"[AVISO] No se pudo leer {img_name}")
            continue

        # ROI de cara si corresponde
        roi_bgr, face_rect = (None, None)
        if not args.no_face and Path(args.cascade).exists():
            roi_bgr, face_rect = get_roi_from_face(frame, Path(args.cascade))

        crop = roi_bgr if roi_bgr is not None else frame
        x = preprocess_bgr(crop, (W, H))

        interpreter.set_tensor(in_idx, x)
        interpreter.invoke()
        probs = interpreter.get_tensor(out_idx)[0]
        cls_id = int(np.argmax(probs))
        conf = float(probs[cls_id])

        label = f"{class_names[cls_id]} ({conf:.2f})"
        print(f"{img_name} → {label}")

        # Dibujo visual opcional
        if args.show:
            if face_rect is not None:
                x0, y0, w, h = face_rect
                cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + h), (0, 255, 255), 2)
            draw_label(frame, label, (10, 30))
            cv2.imshow("Resultado", frame)
            key = cv2.waitKey(0) & 0xFF
            if key == ord("q"):
                break

    cv2.destroyAllWindows()
    print("\nProcesamiento completado.")


if __name__ == "__main__":
    main()
