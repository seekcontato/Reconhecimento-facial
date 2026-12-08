#!/usr/bin/env python3
"""
vivo.py — Video AO VIVO no NAVEGADOR (igual ao projeto antigo)

Como funciona:
    - Este script sobe uma pagina em http://127.0.0.1:5000
    - O navegador do celular abre a camera (getUserMedia) e mostra o video
    - A cada ~300 ms a pagina manda um frame pro servidor, que reconhece
      os rostos com YuNet + SFace e devolve os nomes
    - A pagina desenha as caixas e os nomes por cima do video

    Sem app externo, sem IP Webcam: e tudo no navegador, como era antes.
    E so escuta em 127.0.0.1 (neste aparelho) — nada aberto pra rede.

Uso:
    1) python vivo.py
    2) Abra http://127.0.0.1:5000 no navegador do celular
    3) Toque em "Iniciar camera" e permita o acesso a camera

    Alem dos rostos (caixa verde), objetos em geral aparecem em caixas
    azuis (YOLO11x); o modelo de objetos (~228 MB) baixa sozinho na
    primeira execucao.

Opcoes:
    --porta   porta da pagina (padrao: 5000)
    --limiar  limiar de cosseno do SFace (padrao: o de rosto.py)
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from rosto import Reconhecedor, LIMIAR_PADRAO

try:
    from objetos import DetectorObjetos
except Exception:
    DetectorObjetos = None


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
    """Retorna lista de dicts (caixa, nome, nota) de todos os rostos."""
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
        x, y, fw, fh = (int(v) for v in rosto[0:4])
        saida.append({"x": x, "y": y, "w": fw, "h": fh,
                      "nome": nome, "nota": round(nota, 2)})
    return saida


PAGINA = """<!DOCTYPE html>
<html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reconhecimento ao vivo</title>
<style>
  body{margin:0;background:#111;color:#eee;font-family:sans-serif;text-align:center}
  #caixa{position:relative;display:inline-block;max-width:100%}
  video,canvas{max-width:100%;display:block}
  canvas{position:absolute;left:0;top:0}
  button{font-size:18px;padding:10px 22px;margin:14px;border:0;border-radius:8px;background:#2a7;color:#fff}
  #status{color:#bbb;margin:8px}
</style></head>
<body>
<h3>Reconhecimento facial ao vivo</h3>
<button id="btn">Iniciar camera</button>
<button id="btnVirar">Virar camera</button>
<div id="status">Toque no botao e permita a camera.</div>
<div id="fps"></div>
<div id="caixa">
  <video id="vid" autoplay playsinline muted></video>
  <canvas id="overlay"></canvas>
</div>
<canvas id="cap" style="display:none"></canvas>
<script>
var vid = document.getElementById('vid');
var overlay = document.getElementById('overlay');
var cap = document.getElementById('cap');
var status = document.getElementById('status');
var rodando = false;
var feitos = 0;
var ultimo = Date.now();
var modoAtual = 'user';
var streamAtual = null;

function iniciar(modo){
  modoAtual = modo;
  if(streamAtual){
    streamAtual.getTracks().forEach(function(t){ t.stop(); });
  }
  navigator.mediaDevices.getUserMedia({video:{facingMode: modo}, audio:false})
  .then(function(stream){
    streamAtual = stream;
    vid.srcObject = stream;
    vid.style.transform = (modo === 'user') ? 'scaleX(-1)' : 'none';
    status.textContent = 'Camera ' + (modo === 'user' ? 'frontal' : 'traseira') + '. Reconhecendo...';
    if(!rodando){ rodando = true; setTimeout(ciclo, 500); }
  })
  .catch(function(e){ status.textContent = 'Erro na camera: ' + e.message; });
}

document.getElementById('btn').onclick = function(){ iniciar(modoAtual); };
document.getElementById('btnVirar').onclick = function(){
  iniciar(modoAtual === 'user' ? 'environment' : 'user');
};

function ciclo(){
  if(!rodando) return;
  if(vid.videoWidth > 0){
    var W = 320;
    var H = Math.round(W * vid.videoHeight / vid.videoWidth);
    cap.width = W; cap.height = H;
    cap.getContext('2d').drawImage(vid, 0, 0, W, H);
    cap.toBlob(function(blob){
      fetch('/frame', {method:'POST', body: blob})
      .then(function(r){ return r.json(); })
      .then(function(d){
        desenhar(d);
        feitos++;
        var agora = Date.now();
        if(agora - ultimo >= 1000){
          document.getElementById('fps').textContent = feitos + ' frames/s';
          feitos = 0; ultimo = agora;
        }
        setTimeout(ciclo, 0);
      })
      .catch(function(){ setTimeout(ciclo, 500); });
    }, 'image/jpeg', 0.55);
  } else {
    setTimeout(ciclo, 300);
  }
}

function desenhar(d){
  overlay.width = vid.clientWidth;
  overlay.height = vid.clientHeight;
  var ctx = overlay.getContext('2d');
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  var sx = overlay.width / d.largura, sy = overlay.height / d.altura;
  ctx.lineWidth = 2; ctx.font = '16px sans-serif';
  d.rostos.forEach(function(r){
    ctx.strokeStyle = (r.nome === 'Desconhecido') ? '#fa0' : '#0f0';
    ctx.fillStyle = ctx.strokeStyle;
    var mx = (modoAtual === 'user') ? overlay.width - (r.x + r.w) * sx : r.x * sx;
    ctx.strokeRect(mx, r.y*sy, r.w*sx, r.h*sy);
    ctx.fillText(r.nome + ' ' + r.nota, mx, Math.max(16, r.y*sy - 6));
  });
  (d.objetos || []).forEach(function(r){
    ctx.strokeStyle = '#0af'; ctx.fillStyle = '#0af';
    var mx2 = (modoAtual === 'user') ? overlay.width - (r.x + r.w) * sx : r.x * sx;
    ctx.strokeRect(mx2, r.y*sy, r.w*sx, r.h*sy);
    ctx.fillText(r.rotulo + ' ' + r.nota, mx2, Math.max(16, r.y*sy - 6));
  });
  if(d.rostos.length > 0){
    status.textContent = d.rostos.map(function(r){ return r.nome; }).join(', ');
  }
}
</script>
</body></html>"""


def main():
    ap = argparse.ArgumentParser(description="Reconhecimento facial ao vivo no navegador")
    ap.add_argument("--porta", type=int, default=5000)
    ap.add_argument("--limiar", type=float, default=LIMIAR_PADRAO)
    args = ap.parse_args()

    rec = Reconhecedor(limiar=args.limiar)
    banco = Banco(rec)
    if not banco.itens:
        print("Aviso: nenhum rosto cadastrado. Rode antes: python rosto.py cadastrar <nome>")
    det_obj = None
    if DetectorObjetos is not None:
        try:
            det_obj = DetectorObjetos()
            print("Objetos ativados (YOLO11x, caixas azuis).")
        except Exception as e:
            print("Aviso: sem deteccao de objetos (" + str(e) + ")")
    trava = threading.Lock()
    if det_obj is not None:
        ultimo = {"frame": None, "objetos": []}

        def laco_objetos():
            visto = None
            while True:
                frame = ultimo["frame"]
                if frame is None or frame is visto:
                    time.sleep(0.05)
                    continue
                visto = frame
                try:
                    ultimo["objetos"] = det_obj.detectar(frame)
                except Exception:
                    pass

        threading.Thread(target=laco_objetos, daemon=True).start()
    cv2 = rec.cv2

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                corpo = PAGINA.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(corpo)))
                self.end_headers()
                self.wfile.write(corpo)
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/frame":
                self.send_error(404)
                return
            tamanho = int(self.headers.get("Content-Length", 0))
            dados = self.rfile.read(tamanho)
            frame = cv2.imdecode(np.frombuffer(dados, np.uint8),
                                 cv2.IMREAD_COLOR)
            rostos, largura, altura = [], 0, 0
            objetos = []
            if frame is not None:
                altura, largura = frame.shape[:2]
                with trava:
                    rostos = reconhecer_todos(rec, banco, frame)
                if det_obj is not None:
                    ultimo["frame"] = frame
                    objetos = ultimo["objetos"]
            corpo = json.dumps({"rostos": rostos, "objetos": objetos,
                                "largura": largura,
                                "altura": altura}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(corpo)))
            self.end_headers()
            self.wfile.write(corpo)

        def log_message(self, *a):
            pass

    servidor = ThreadingHTTPServer(("127.0.0.1", args.porta), Handler)
    print(f"Abra no navegador: http://127.0.0.1:{args.porta} (so neste aparelho)")
    servidor.serve_forever()


if __name__ == "__main__":
    main()
