#!/usr/bin/env python3
"""
conversa.py — Junta as duas pecas, e so isso:

    rosto.py        sabe QUEM esta na frente da camera
    luna_cliente.py manda a conversa pro Luna.cpp, que sabe conversar

Fluxo: reconhece a pessoa uma vez -> abre a conversa ja dizendo ao Luna
quem e -> a pessoa digita e o Luna responde (a conversa continua no Luna,
que guarda o historico em memoria). Com --voz, a resposta e falada pelo
termux-tts-speak.

Antes de rodar, suba o Luna:
    ./build/luna serve -m qwen2.5 --port 8080

Uso:
    python conversa.py [--foto arquivo.jpg] [--voz] [--luna http://127.0.0.1:8080]
Comandos na conversa: /sair, /trocar (reconhecer de novo)
"""
import argparse
import shutil
import subprocess

from rosto import Reconhecedor, carregar_imagem
from luna_cliente import LunaCliente


def falar(texto):
    if shutil.which("termux-tts-speak"):
        subprocess.run(["termux-tts-speak", texto], check=False)


def quem_esta(rec, foto):
    imagem = carregar_imagem(rec.cv2, foto)
    nome, nota, _ = rec.reconhecer(imagem)
    return nome, nota


def main():
    ap = argparse.ArgumentParser(description="Conversa com o Luna sabendo quem voce e")
    ap.add_argument("--foto", help="foto para reconhecer (sem: usa a camera)")
    ap.add_argument("--voz", action="store_true", help="falar as respostas em voz alta")
    ap.add_argument("--luna", default="http://127.0.0.1:8080")
    args = ap.parse_args()

    rec = Reconhecedor()
    luna = LunaCliente(args.luna)

    nome, nota = quem_esta(rec, args.foto)
    if nome is None:
        print("Nenhum rosto encontrado. Vou tratar voce como visitante.")
        nome = "visitante"
    elif nome == "Desconhecido":
        print("Rosto nao reconhecido. Vou tratar voce como visitante.")
    else:
        print(f"Reconheci: {nome} (confianca {nota:.3f})")

    luna.nova_conversa()
    abertura = (f"[Contexto: quem esta conversando com voce agora e {nome}. "
                f"Cumprimente {nome} pelo nome, em portugues, de forma breve.]")
    try:
        resposta = luna.perguntar(abertura, max_tokens=80)
    except ConnectionError as e:
        print(e)
        return
    print(f"Luna: {resposta}")
    if args.voz:
        falar(resposta)

    while True:
        try:
            texto = input(f"{nome}: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not texto:
            continue
        if texto == "/sair":
            break
        if texto == "/trocar":
            nome, nota = quem_esta(rec, args.foto)
            nome = nome or "visitante"
            luna.nova_conversa()
            print(f"Agora conversando com: {nome}")
            continue
        try:
            resposta = luna.perguntar(texto)
        except ConnectionError as e:
            print(e)
            break
        print(f"Luna: {resposta}")
        if args.voz:
            falar(resposta)


if __name__ == "__main__":
    main()
