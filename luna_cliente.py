#!/usr/bin/env python3
"""
luna_cliente.py — Cliente minimo do servidor do Luna.cpp (projeto do Sergio)

API do Luna (ver README do Luna.cpp):
    POST /api/generate {"prompt": "...", "temp": 0.7, "max_tokens": 300}
        -> stream ndjson: {"type":"token","text":...} ... {"type":"done","text":...}
    POST /api/reset     -> nova conversa
    GET  /api/models    -> modelos disponiveis

So stdlib: nenhum pacote novo.
"""
import json
import urllib.request
import urllib.error


class LunaCliente:
    def __init__(self, base="http://127.0.0.1:8080", timeout=300):
        self.base = base.rstrip("/")
        self.timeout = timeout

    def _post(self, caminho, corpo=None):
        dados = json.dumps(corpo or {}).encode("utf-8")
        req = urllib.request.Request(
            self.base + caminho, data=dados,
            headers={"Content-Type": "application/json"}, method="POST")
        return urllib.request.urlopen(req, timeout=self.timeout)

    def perguntar(self, prompt, temp=0.7, max_tokens=300):
        """Manda o prompt e devolve o texto final completo."""
        try:
            resp = self._post("/api/generate",
                              {"prompt": prompt, "temp": temp,
                               "max_tokens": max_tokens})
        except urllib.error.URLError:
            raise ConnectionError(
                f"Nao consegui falar com o Luna em {self.base}.\n"
                "Ele esta rodando? Ex.: ./build/luna serve -m qwen2.5 --port 8080")
        texto_final, acumulado = None, ""
        for linha in resp:
            linha = linha.strip()
            if not linha:
                continue
            try:
                ev = json.loads(linha)
            except json.JSONDecodeError:
                continue
            if ev.get("type") == "token":
                acumulado += ev.get("text", "")
            elif ev.get("type") == "done":
                texto_final = ev.get("text", acumulado)
            elif ev.get("type") == "error":
                raise RuntimeError(ev.get("error", "erro no Luna"))
        return texto_final if texto_final is not None else acumulado

    def nova_conversa(self):
        try:
            self._post("/api/reset").read()
        except urllib.error.URLError:
            pass

    def modelos(self):
        with urllib.request.urlopen(self.base + "/api/models",
                                    timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))
