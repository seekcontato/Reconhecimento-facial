#!/usr/bin/env python3
"""Baixa os dois modelos ONNX do OpenCV Zoo para a pasta modelos/."""
import os
import sys
import urllib.request

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modelos")

MODELOS = {
    "face_detection_yunet_2023mar.onnx": [
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
    ],
    "face_recognition_sface_2021dec.onnx": [
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx",
    ],
}

TAMANHO_MIN = {"face_detection_yunet_2023mar.onnx": 100_000,
               "face_recognition_sface_2021dec.onnx": 10_000_000}


def main():
    os.makedirs(BASE, exist_ok=True)
    for nome, urls in MODELOS.items():
        destino = os.path.join(BASE, nome)
        if os.path.exists(destino) and os.path.getsize(destino) >= TAMANHO_MIN[nome]:
            print(f"ja existe: {nome} ({os.path.getsize(destino) // 1024} KB)")
            continue
        for url in urls:
            try:
                print(f"baixando {nome} ...")
                urllib.request.urlretrieve(url, destino)
                if os.path.getsize(destino) >= TAMANHO_MIN[nome]:
                    print(f"ok: {nome} ({os.path.getsize(destino) // 1024} KB)")
                    break
            except Exception as e:
                print(f"falhou ({url}): {e}")
        else:
            sys.exit(f"Nao consegui baixar {nome}. Verifique a internet.")
    print("Modelos prontos em modelos/")


if __name__ == "__main__":
    main()
