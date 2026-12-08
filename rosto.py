#!/usr/bin/env python3
"""
rosto.py — Reconhecimento facial LIMPO (uma tarefa só: saber quem é quem)

Pipeline:
    YuNet  -> detecta o rosto e os 5 pontos (olhos, nariz, boca)
    SFace  -> alinha o rosto e gera o embedding de 128 numeros (identidade)
    Banco  -> embeddings salvos em rostos/<nome>.npy, comparados por cosseno

Sem "cerebro", sem memoria visual, sem mapeamento com texto.
O banco antigo (vetores de pixels 4096/2200) NAO e compativel com o SFace:
e preciso recadastrar as pessoas (ver README.md).

Uso:
    python rosto.py cadastrar <nome> [--foto arquivo.jpg]
    python rosto.py reconhecer [--foto arquivo.jpg]
    python rosto.py listar
    python rosto.py remover <nome>
Sem --foto, usa a camera via termux-camera-photo (Termux).
"""
import argparse
import os
import subprocess
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
PASTA_MODELOS = os.path.join(BASE, "modelos")
PASTA_ROSTOS = os.path.join(BASE, "rostos")
ARQ_YUNET = os.path.join(PASTA_MODELOS, "face_detection_yunet_2023mar.onnx")
ARQ_SFACE = os.path.join(PASTA_MODELOS, "face_recognition_sface_2021dec.onnx")

# Limiar de cosseno recomendado pelo OpenCV para o SFace.
LIMIAR_PADRAO = 0.363


def _nome_seguro(nome):
    nome = nome.strip()
    for c in ("/", "\\", ".."):
        nome = nome.replace(c, "")
    return nome


class Reconhecedor:
    def __init__(self, limiar=LIMIAR_PADRAO):
        try:
            import cv2
        except ImportError:
            sys.exit("Erro: OpenCV nao instalado. Rode ./instalar.sh")
        self.cv2 = cv2
        for arq in (ARQ_YUNET, ARQ_SFACE):
            if not os.path.exists(arq):
                sys.exit(f"Erro: modelo nao encontrado: {arq}\n"
                         "Rode: python baixar_modelos.py")
        self.detector = cv2.FaceDetectorYN.create(ARQ_YUNET, "", (320, 320),
                                                  0.62, 0.3, 5000)
        self.reconhecedor = cv2.FaceRecognizerSF.create(ARQ_SFACE, "")
        self.limiar = limiar

    # ---------- deteccao + embedding ----------
    def extrair_embedding(self, imagem):
        """Retorna (embedding 128 normalizado, caixa) do maior rosto, ou (None, None)."""
        cv2 = self.cv2
        h, w = imagem.shape[:2]
        self.detector.setInputSize((w, h))
        _, rostos = self.detector.detect(imagem)
        if rostos is None or len(rostos) == 0:
            return None, None
        rosto = max(rostos, key=lambda r: r[2] * r[3])
        alinhado = self.reconhecedor.alignCrop(imagem, rosto)
        vetor = self.reconhecedor.feature(alinhado).flatten().astype(np.float32)
        norma = np.linalg.norm(vetor)
        if norma > 0:
            vetor /= norma
        caixa = tuple(int(v) for v in rosto[0:4])
        return vetor, caixa

    # ---------- banco de rostos ----------
    def _caminho(self, nome):
        return os.path.join(PASTA_ROSTOS, _nome_seguro(nome) + ".npy")

    def cadastrar(self, nome, imagem):
        vetor, _ = self.extrair_embedding(imagem)
        if vetor is None:
            return False
        os.makedirs(PASTA_ROSTOS, exist_ok=True)
        caminho = self._caminho(nome)
        if os.path.exists(caminho):
            atual = np.load(caminho)
            atual = atual.reshape(1, -1) if atual.ndim == 1 else atual
            novo = np.vstack([atual, vetor])
        else:
            novo = vetor.reshape(1, -1)
        np.save(caminho, novo)
        return True

    def listar(self):
        if not os.path.exists(PASTA_ROSTOS):
            return []
        saida = []
        for arq in sorted(os.listdir(PASTA_ROSTOS)):
            if arq.endswith(".npy"):
                arr = np.load(os.path.join(PASTA_ROSTOS, arq))
                n = 1 if arr.ndim == 1 else arr.shape[0]
                saida.append((arq[:-4], n))
        return saida

    def remover(self, nome):
        caminho = self._caminho(nome)
        if os.path.exists(caminho):
            os.remove(caminho)
            return True
        return False

    def reconhecer(self, imagem):
        """Retorna (nome, nota). nome='Desconhecido' se abaixo do limiar."""
        vetor, caixa = self.extrair_embedding(imagem)
        if vetor is None:
            return None, 0.0, None
        melhor_nome, maior_nota = "Desconhecido", -1.0
        for nome, _ in self.listar():
            arr = np.load(self._caminho(nome)).astype(np.float32)
            arr = arr.reshape(1, -1) if arr.ndim == 1 else arr
            notas = arr @ vetor
            nota = float(notas.max())
            if nota > maior_nota:
                maior_nota, melhor_nome = nota, nome
        if maior_nota < self.limiar:
            return "Desconhecido", max(maior_nota, 0.0), caixa
        return melhor_nome, maior_nota, caixa


# ---------- entrada de imagem ----------
def tirar_foto(caminho="captura.jpg", camera="1"):
    try:
        subprocess.run(["termux-camera-photo", "-c", camera, caminho],
                       check=True, timeout=20)
    except FileNotFoundError:
        sys.exit("Erro: termux-camera-photo nao encontrado. Rode ./instalar.sh")
    except subprocess.SubprocessError:
        sys.exit("Erro na camera. Veja se o Termux:API esta instalado e com permissao.")
    return caminho


def carregar_imagem(cv2, foto):
    caminho = foto if foto else tirar_foto()
    imagem = cv2.imread(caminho)
    if imagem is None:
        sys.exit(f"Erro: nao consegui ler a imagem: {caminho}")
    return imagem


def main():
    ap = argparse.ArgumentParser(description="Reconhecimento facial limpo (YuNet + SFace)")
    ap.add_argument("--limiar", type=float, default=LIMIAR_PADRAO)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("cadastrar"); p.add_argument("nome"); p.add_argument("--foto")
    p = sub.add_parser("reconhecer"); p.add_argument("--foto")
    sub.add_parser("listar")
    p = sub.add_parser("remover"); p.add_argument("nome")

    args = ap.parse_args()
    rec = Reconhecedor(limiar=args.limiar)

    if args.cmd == "cadastrar":
        imagem = carregar_imagem(rec.cv2, args.foto)
        if rec.cadastrar(args.nome, imagem):
            print(f"Rosto de '{args.nome}' cadastrado.")
        else:
            print("Nenhum rosto detectado. Tente com mais luz, de frente.")
    elif args.cmd == "reconhecer":
        imagem = carregar_imagem(rec.cv2, args.foto)
        nome, nota, _ = rec.reconhecer(imagem)
        if nome is None:
            print("Nenhum rosto encontrado na imagem.")
        else:
            print(f"Resultado: {nome} | confianca: {nota:.3f}")
    elif args.cmd == "listar":
        perfis = rec.listar()
        if not perfis:
            print("Nenhum rosto cadastrado.")
        for nome, n in perfis:
            print(f"{nome}: {n} amostra(s)")
    elif args.cmd == "remover":
        print("Removido." if rec.remover(args.nome) else "Perfil nao encontrado.")


if __name__ == "__main__":
    main()
