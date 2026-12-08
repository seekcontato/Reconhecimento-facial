#!/data/data/com.termux/files/usr/bin/bash
# Instala as dependencias no Termux e baixa os modelos (YuNet + SFace).
set -e
pkg update -y
pkg install -y python opencv-python python-numpy termux-api
termux-setup-storage || true
python baixar_modelos.py
echo "Pronto. Teste com: python rosto.py listar"
