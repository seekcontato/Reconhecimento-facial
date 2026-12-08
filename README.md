# Rosto Limpo — reconhecimento facial + Luna.cpp

Refação **do zero** do projeto `reconhecimento_facial`, feita a pedido do Sergio.
O projeto original continua intacto, do jeito que estava.

## O que foi tirado (e por quê)

O original foi crescendo e misturou um experimento que **não deu certo**:
um “cérebro” que tentava enxergar e mapear a visão com texto
(`ver_copiar.py`, memória visual, codebook de imagens, associações
visão↔texto, leitura com cérebro próprio). Tudo isso saiu.

Também saíram as duplicações: três/três jeitos de fazer a mesma coisa
(`rosto.py`, `ao_vivo.py`, `vivo_terminal.py`, `vivo_120fps.py`…),
a rede de sinapses caseira e os servidores de vídeo abertos em `0.0.0.0`.

## O que ficou — uma tarefa só

| Peça | Arquivo | Papel |
|---|---|---|
| YuNet (ONNX, OpenCV Zoo) | `modelos/` | Detecta o rosto e os 5 pontos |
| SFace (ONNX, OpenCV Zoo) | `modelos/` | Gera o embedding de 128 números da pessoa |
| Reconhecedor | `rosto.py` | Cadastra e reconhece por cosseno (limiar 0,363) |
| Cliente do Luna | `luna_cliente.py` | Fala com o servidor do **Luna.cpp** (`/api/generate`) |
| Conversa | `conversa.py` | Junta os dois: reconhece quem é e conversa pelo Luna |

Antes o reconhecimento comparava **pixels** (vetores 4096/2200). Agora compara
**identidade** (embedding do SFace) — é o salto de qualidade do projeto.

## ⚠️ Recadastro obrigatório

O banco antigo (`rostos_salvos/*.npy`) guarda vetores de pixels e **não**
converte para embedding do SFace. É preciso recadastrar cada pessoa:

```bash
python rosto.py cadastrar "Sergio Tavares"
python rosto.py cadastrar "Paula"
# ... e os demais, olhando para a câmera, com boa luz
```

Dica: cadastre 2–3 vezes por pessoa, em luzes/ângulos um pouco diferentes.

## Como usar (Termux)

```bash
./instalar.sh                    # dependências + modelos (~37 MB)
python rosto.py listar           # quem está cadastrado
python rosto.py reconhecer       # tira foto e diz quem é

# Conversa com o Luna sabendo quem você é:
# 1) em outro terminal, suba o Luna:
./build/luna serve -m qwen2.5 --port 8080
# 2) aqui:
python conversa.py               # reconhece e abre a conversa
python conversa.py --voz         # idem, com as respostas faladas
```

## Estrutura

```
rosto-limpo/
├── rosto.py           # detecção + reconhecimento (YuNet + SFace)
├── luna_cliente.py    # cliente da API do Luna.cpp (só stdlib)
├── conversa.py        # rosto -> Luna: conversa sabendo quem você é
├── baixar_modelos.py  # baixa YuNet e SFace do OpenCV Zoo
├── instalar.sh        # Termux: pacotes + modelos
├── modelos/           # .onnx baixados
└── rostos/            # embeddings cadastrados (um .npy por pessoa)
```
