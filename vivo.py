#!/usr/bin/env python3
"""
vivo.py — Video AO VIVO do projeto limpo (YuNet + SFace em tempo real)

Como funciona:
    - A camera vem do app IP Webcam (Android), que transmite em
      http://127.0.0.1:8080/video — o mesmo esquema do ao_vivo antigo.
    - Este script le o stream, detecta e reconhece os rostos frame a frame
      (processa 1 a cada N frames e reutiliza o resultado nos demais).
    - A imagem anotada (caixas + nomes) e servida em http://127.0.0.1:5000
      SOMENTE no proprio aparelho (127.0.0.1) — diferente do projeto antigo,
      que expunha a camera para toda a rede Wi-Fi.

Uso:
    1) Abra o app IP Webcam no celular e toque em "Start server".
       (Se for usar junto com o Luna, que tambem usa a porta 8080,
        mude a porta do IP Webcam para 8081 nas configuracoes dele
        e rode: python vivo.py --url http://127.0.0.1:8081/video)
    2) python vivo.py
    3) Abra http://127.0.0.1:5000 no navegador do celular.

Opcoes:
    --url     fonte de video (padrao: http://127.0.0.1:8080/video;
              pode ser um numero de webcam, no PC, ou arquivo de video)
    --porta   porta da pagina (padrao: 5000)
    --pular   processa 1 a cada N frames (padrao: 3)
    --limiar  limiar de cosseno do SFace (padrao: o de rosto.py)
"""
import argparse
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from rosto import Reconhecedor, LIMIAR_PADRAO


class Banco:
    """Embeddings cadastrados, carregados uma vez na memoria."""

    def __init__(self, rec):
        self.itens = []  # (nome, matriz (n,128) normalizada)
        for nome, _ in rec.listar():
            arr = np.load(rec._caminho(nome)).astype(np.float32)
            arr = arr.reshape(1, -1) if arr.ndim == 1 else arr
            normas = np.linalg.norm(arr, axis=1, keepdims=True)
            normas[normas == 0] = 1.0
            self.itens.append((nome, arr / normas))

    def identificar(self, vetor, limiar):
        melhor_nome, maior_nota = "Desconhecido", -1.0
        for nome, mat in self.itens:
            nota = float((mat @ vetor).max())
            if nota > maior_nota:
                maior_nota, melhor_nome = nota, nome
        if maior_nota < limiar:
            return "Desconhecido", max(maior_nota, 0.0)
        return melhor_nome, maior_nota


def reconhecer_todos(rec, banco, imagem):
    """Retorna lista de (caixa, nome, nota) para todos os rostos do frame."""
    cv2 = rec.cv2
    h, w = imagem.shape[:2]
    rec.detector.setInputSize((w, h))
    _, rostos = rec.detector.detect(imagem)
    saida = []
    if rostos is None:
        return saida
    for rosto in rostos:
        alinhado = rec.reconhecedor.alignCrop(imagem, rosto)
        vetor = rec.reconhecedor.feature(alinhado).flatten().astype(np.float32)
        norma = np.linalg.norm(vetor)
        if norma > 0:
            vetor /= norma
        nome, nota = banco.identificar(vetor, rec.limiar)
        caixa = tuple(int(v) for v in rosto[0:4])
        saida.append((caixa, nome, nota))
    return saida


class Estado:
    def __init__(self):
        self.lock = threading.Lock()
        self.jpeg = None


def capturar(rec, banco, fonte, pular, estado):
    cv2 = rec.cv2
    cap = cv2.VideoCapture(fonte)
    if not cap.isOpened():
        print(f"Erro: nao consegui abrir a fonte de video: {fonte}")
        print("O IP Webcam esta rodando? Confira o endereco na tela do app.")
        return
    resultados, quadro = [], 0
    t0, fps = time.time(), 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.2)
            continue
        if frame.shape[1] > 640:
            escala = 640 / frame.shape[1]
            frame = cv2.resize(frame, (640, int(frame.shape[0] * escala)))
        quadro += 1
        if quadro % pular == 0:
            resultados = reconhecer_todos(rec, banco, frame)
            agora = time.time()
            fps = pular / max(agora - t0, 1e-6)
            t0 = agora
        for (x, y, w, h), nome, nota in resultados:
            cor = (0, 200, 0) if nome != "Desconhecido" else (0, 165, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), cor, 2)
            cv2.putText(frame, f"{nome} {nota:.2f}", (x, max(20, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, cor, 2)
        cv2.putText(frame, f"{fps:.1f} fps", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        ok, buf = cv2.imencode(".jpg", frame,
                               [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            with estado.lock:
                estado.jpeg = buf.tobytes()


PAGINA = """<!DOCTYPE html><html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reconhecimento ao vivo</title></head>
<body style="margin:0;background:#111;color:#eee;font-family:sans-serif;text-align:center">
<h3>Reconhecimento facial ao vivo</h3>
<img src="/stream" style="max-width:100%">
</body></html>"""


def servir(estado, porta):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                corpo = PAGINA.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(corpo)))
                self.end_headers()
                self.wfile.write(corpo)
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type",
                                 "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        with estado.lock:
                            jpeg = estado.jpeg
                        if jpeg:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n")
                            self.wfile.write(jpeg)
                            self.wfile.write(b"\r\n")
                        time.sleep(0.05)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(404)

        def log_message(self, *a):
            pass

    servidor = ThreadingHTTPServer(("127.0.0.1", porta), Handler)
    print(f"Pagina ao vivo em http://127.0.0.1:{porta} (so neste aparelho)")
    servidor.serve_forever()


def main():
    ap = argparse.ArgumentParser(description="Reconhecimento facial ao vivo (YuNet + SFace)")
    ap.add_argument("--url", default="http://127.0.0.1:8080/video")
    ap.add_argument("--porta", type=int, default=5000)
    ap.add_argument("--pular", type=int, default=3)
    ap.add_argument("--limiar", type=float, default=LIMIAR_PADRAO)
    args = ap.parse_args()

    rec = Reconhecedor(limiar=args.limiar)
    banco = Banco(rec)
    if not banco.itens:
        print("Aviso: nenhum rosto cadastrado. Rode antes: python rosto.py cadastrar <nome>")

    fonte = int(args.url) if args.url.isdigit() else args.url
    estado = Estado()
    t = threading.Thread(target=capturar,
                         args=(rec, banco, fonte, max(args.pular, 1), estado),
                         daemon=True)
    t.start()
    servir(estado, args.porta)


if __name__ == "__main__":
    main()
