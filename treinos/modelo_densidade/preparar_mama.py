"""
Normalização "só a mama" para o classificador de densidade (reduz a diferença filme × digital).

Para cada mamografia já reduzida (lado maior 1536 px, percentis 1-99):
  1) máscara da mama = maior região conectada acima de um limiar baixo (tira fundo, etiquetas,
     marcas de filme e réguas, que só existem no CBIS-DDSM);
  2) fora da mama = 0;
  3) contraste padronizado com os percentis 1 e 99 dos pixels DA MAMA (o fundo preto não entra na conta).
Não usa equalização de histograma: ela forçaria todas as mamas a ter a mesma distribuição de brilho
e apagaria justamente a informação de densidade.

Uso:  python3 preparar_mama.py [--dados ~/MARIA/dados/preparados/deteccao]
Saída: <dados>/imagens_mama/<chave>.png  (+ uma prancha de conferência em <dados>/conferencia_mama.png)
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


def isolar_mama(u8):
    """uint8 (H, W) -> uint8 (H, W) só com a mama, contraste padronizado dentro dela."""
    img = u8.astype(np.float32)
    suave = ndimage.uniform_filter(img, 9)
    mask = suave > max(12.0, np.percentile(suave, 5) + 8)
    rot, n = ndimage.label(mask)
    if n == 0:
        return u8
    tamanhos = ndimage.sum(mask, rot, range(1, n + 1))
    mask = rot == (int(np.argmax(tamanhos)) + 1)
    mask = ndimage.binary_fill_holes(ndimage.binary_closing(mask, iterations=5))
    if mask.sum() < 0.02 * mask.size:
        return u8
    lo, hi = np.percentile(img[mask], [1, 99])
    if hi <= lo:
        return u8
    out = np.clip((img - lo) / (hi - lo), 0, 1) * 255
    out[~mask] = 0
    return out.astype(np.uint8)


def processar(tarefa):
    origem, destino = tarefa
    u8 = np.asarray(Image.open(origem).convert("L"))
    Image.fromarray(isolar_mama(u8)).save(destino)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dados", default=os.path.expanduser("~/MARIA/dados/preparados/deteccao"))
    args = ap.parse_args()
    pasta = Path(args.dados)
    (pasta / "imagens_mama").mkdir(exist_ok=True)
    origens = sorted((pasta / "imagens").glob("*.png"))
    with ProcessPoolExecutor(12) as ex:
        list(ex.map(processar, [(o, pasta / "imagens_mama" / o.name) for o in origens], chunksize=16))
    # prancha: 4 CBIS + 4 CDD, original em cima e normalizada embaixo
    amostra = [o for o in origens if o.name.startswith("P_")][::400][:4] + \
              [o for o in origens if o.name.startswith("CDD_")][::150][:4]
    tiles = []
    for o in amostra:
        a = Image.open(o).convert("L"); b = Image.open(pasta / "imagens_mama" / o.name).convert("L")
        a.thumbnail((200, 300)); b.thumbnail((200, 300))
        t = Image.new("L", (200, 600)); t.paste(a, (0, 0)); t.paste(b, (0, 300)); tiles.append(t)
    prancha = Image.new("L", (200 * len(tiles), 600))
    for i, t in enumerate(tiles):
        prancha.paste(t, (200 * i, 0))
    prancha.save(pasta / "conferencia_mama.png")
    print(f"{len(origens)} imagens normalizadas em {pasta / 'imagens_mama'}")


if __name__ == "__main__":
    main()
