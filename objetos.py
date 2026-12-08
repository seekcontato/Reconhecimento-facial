#!/usr/bin/env python3
"""
objetos.py — Deteccao de objetos em geral (YOLO11x, classes COCO)

Detecta umas 80 categorias: pessoa, cachorro, gato, carro, cadeira,
celular, garrafa, livro... (animais vem junto no pacote COCO).
Os rotulos sao devolvidos em portugues.

Modelo: YOLO11x — o MAIS PESADO e capaz da linha YOLO (57 milhoes de
parametros, topo do benchmark COCO). Escolha do Sergio: capacidade
maxima, sem se importar com peso/velocidade. O arquivo
(objetos_yolo11x.onnx, ~228 MB) e baixado automaticamente na
primeira vez, pra pasta modelos/.
"""
import os
import urllib.request

import cv2
import numpy as np

_URLS = [
    "https://huggingface.co/sdrangel/object_detection/resolve/main/yolo11x.onnx",
    "https://huggingface.co/sdrangel/object_detection/resolve/main/yolo11l.onnx",
]

COCO_PT = [
    "pessoa", "bicicleta", "carro", "moto", "aviao", "onibus", "trem",
    "caminhao", "barco", "semaforo", "hidrante", "placa de pare",
    "parquimetro", "banco", "passaro", "gato", "cachorro", "cavalo",
    "ovelha", "vaca", "elefante", "urso", "zebra", "girafa", "mochila",
    "guarda-chuva", "bolsa", "gravata", "mala", "frisbee", "esquis",
    "snowboard", "bola", "pipa", "taco de beisebol", "luva de beisebol",
    "skate", "prancha de surf", "raquete de tenis", "garrafa",
    "taca de vinho", "copo", "garfo", "faca", "colher", "tigela",
    "banana", "maca", "sanduiche", "laranja", "brocolis", "cenoura",
    "cachorro-quente", "pizza", "rosquinha", "bolo", "cadeira", "sofa",
    "vaso de planta", "cama", "mesa de jantar", "vaso sanitario", "TV",
    "notebook", "mouse", "controle remoto", "teclado", "celular",
    "micro-ondas", "forno", "torradeira", "pia", "geladeira", "livro",
    "relogio", "vaso", "tesoura", "ursinho", "secador de cabelo",
    "escova de dentes",
]

LIMIAR_OBJ = 0.35


def _baixar(destino):
    os.makedirs(os.path.dirname(destino), exist_ok=True)
    print("Baixando o modelo de objetos (YOLO11x, ~228 MB)...")
    for url in _URLS:
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r, \
                    open(destino, "wb") as f:
                f.write(r.read())
            if os.path.getsize(destino) > 1_000_000:
                print("Modelo de objetos baixado.")
                return
        except Exception:
            pass
    raise RuntimeError("nao consegui baixar o modelo de objetos; "
                       "verifique a internet")


class DetectorObjetos:
    def __init__(self, caminho=None):
        if caminho is None:
            base = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "modelos")
            caminho = os.path.join(base, "objetos_yolo11x.onnx")
        if not os.path.exists(caminho):
            _baixar(caminho)
        self.net = cv2.dnn.readNetFromONNX(caminho)
        self.tamanho = None  # (largura, altura) da entrada; detectado no 1o uso

    def _rodar(self, frame, tw, th):
        h, w = frame.shape[:2]
        escala = min(tw / w, th / h)
        nw, nh = int(w * escala), int(h * escala)
        tela = np.full((th, tw, 3), 114, dtype=np.uint8)
        px, py = (tw - nw) // 2, (th - nh) // 2
        tela[py:py + nh, px:px + nw] = cv2.resize(frame, (nw, nh))
        blob = cv2.dnn.blobFromImage(tela, 1 / 255.0, (tw, th),
                                     swapRB=True, crop=False)
        self.net.setInput(blob)
        pred = self.net.forward()[0].T  # (N, 84)
        notas = pred[:, 4:]
        cls = notas.argmax(axis=1)
        conf = notas.max(axis=1)
        sel = conf > LIMIAR_OBJ
        pred, cls, conf = pred[sel], cls[sel], conf[sel]
        caixas = []
        for p in pred:
            bw, bh = p[2] / escala, p[3] / escala
            x = (p[0] - p[2] / 2 - px) / escala
            y = (p[1] - p[3] / 2 - py) / escala
            caixas.append([int(x), int(y), int(bw), int(bh)])
        if not caixas:
            return []
        idx = cv2.dnn.NMSBoxes(caixas, conf.tolist(), LIMIAR_OBJ, 0.45)
        saida = []
        for i in np.array(idx).flatten():
            x, y, bw, bh = caixas[i]
            saida.append({"x": x, "y": y, "w": bw, "h": bh,
                          "rotulo": COCO_PT[int(cls[i])],
                          "nota": round(float(conf[i]), 2)})
        return saida

    def detectar(self, frame):
        """Lista de {x, y, w, h, rotulo, nota} dos objetos do frame."""
        if self.tamanho is not None:
            return self._rodar(frame, *self.tamanho)
        for tamanho in [(640, 640), (640, 480)]:
            try:
                resultado = self._rodar(frame, *tamanho)
                self.tamanho = tamanho
                return resultado
            except Exception:
                continue
        return []
