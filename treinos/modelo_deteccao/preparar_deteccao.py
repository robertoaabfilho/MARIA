"""
Prepara o conjunto de DETECÇÃO a partir do CBIS-DDSM organizado.

Para cada mamografia completa (paciente + lado + vista), junta TODAS as lesões marcadas
(massas e calcificações, de qualquer subconjunto), tira a caixa de cada lesão da máscara de ROI
e salva a imagem reduzida (lado maior = LADO px, percentis 1-99, uint8 PNG) + anotações.

Divisão: paciente com qualquer lesão em *-Test vai INTEIRO para o teste (sem vazamento por paciente).

Uso:  python3 preparar_deteccao.py [--raiz ~/CBIS_DDSM] [--saida ~/MARIA/dados/preparados/deteccao]
Saída: <saida>/imagens/<chave>.png  e  <saida>/anotacoes.csv
"""
import argparse
import glob
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from PIL import Image

LADO = 1536
PADRAO = re.compile(r"P_(\d+)_(LEFT|RIGHT)_(CC|MLO)(?:_(\d+))?")


def normalizar(arr):
    arr = arr.astype(np.float32)
    lo, hi = np.percentile(arr, [1, 99])
    if hi <= lo:
        lo, hi = float(arr.min()), float(arr.max())
    if hi <= lo:
        return np.zeros(arr.shape, np.uint8)
    return (np.clip((arr - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def ler(caminho):
    ds = pydicom.dcmread(caminho)
    arr = ds.pixel_array
    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        arr = arr.max() - arr
    return arr


def processar(tarefa):
    chave, caminho_completa, lesoes, saida = tarefa
    try:
        img = ler(caminho_completa)
    except Exception as e:
        return [], f"{chave}: falha lendo completa ({e})"
    H, W = img.shape
    fator = LADO / max(H, W)
    linhas, avisos = [], []
    for lesao_id, tipo, patologia, arquivos in lesoes:
        # máscara = maior imagem da série da lesão (o recorte é pequeno)
        dims = []
        for f in arquivos:
            try:
                d = pydicom.dcmread(f, stop_before_pixels=True)
                dims.append((int(d.Rows) * int(d.Columns), int(d.Rows), int(d.Columns), f))
            except Exception:
                pass
        if not dims:
            avisos.append(f"{lesao_id}: sem máscara legível")
            continue
        _, h, w, f = max(dims)
        if (h, w) != (H, W):
            if abs(h / w - H / W) > 0.02 or h < H * 0.5:
                avisos.append(f"{lesao_id}: máscara {h}x{w} incompatível com completa {H}x{W}")
                continue
        try:
            m = ler(f) > 0
        except Exception as e:
            avisos.append(f"{lesao_id}: falha lendo máscara ({e})")
            continue
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            avisos.append(f"{lesao_id}: máscara vazia")
            continue
        sy, sx = H / h, W / w
        x0, x1, y0, y1 = xs.min() * sx, (xs.max() + 1) * sx, ys.min() * sy, (ys.max() + 1) * sy
        if (x1 - x0) * (y1 - y0) > 0.5 * H * W:
            avisos.append(f"{lesao_id}: máscara cobre mais da metade da imagem (ignorada)")
            continue
        linhas.append(dict(chave=chave, lesao=lesao_id, tipo=tipo, patologia=patologia,
                           x0=x0 * fator, y0=y0 * fator, x1=x1 * fator, y1=y1 * fator))
    nh, nw = round(H * fator), round(W * fator)
    pequena = Image.fromarray(normalizar(img)).resize((nw, nh), Image.LANCZOS)
    pequena.save(Path(saida) / "imagens" / f"{chave}.png")
    base = dict(chave=chave, largura=nw, altura=nh, largura_orig=W, altura_orig=H)
    if not linhas:
        return [dict(base, lesao="", tipo="", patologia="", x0=np.nan, y0=np.nan, x1=np.nan, y1=np.nan)], "; ".join(avisos)
    return [dict(base, **l) for l in linhas], "; ".join(avisos)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", default=os.path.expanduser("~/CBIS_DDSM"))
    ap.add_argument("--saida", default=os.path.expanduser("~/MARIA/dados/preparados/deteccao"))
    ap.add_argument("--trabalhadores", type=int, default=16)
    args = ap.parse_args()
    raiz, saida = Path(args.raiz), Path(args.saida)
    (saida / "imagens").mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raiz / "cbis_ddsm_mapeamento_completo.csv")
    org = raiz / "cbis_ddsm_organizado"

    def arquivos(r):
        return sorted(glob.glob(str(org / r.Subset / "*" / r.SeriesInstanceUID / "*.dcm")))

    completas, lesoes = {}, {}
    pacientes_teste = set()
    for r in df.itertuples():
        m = PADRAO.search(r.PatientID)
        if not m:
            continue
        num, lado, vista, n = m.groups()
        chave = f"P_{num}_{lado}_{vista}"
        if "Test" in r.Subset:
            pacientes_teste.add(num)
        if r.SeriesDescription == "full mammogram images":
            fs = arquivos(r)
            if fs:
                completas.setdefault(chave, fs[0])
        elif n is not None:
            lid = f"{r.Subset}_{chave}_{n}"
            tipo = "calcificacao" if r.Subset.startswith("Calc") else "massa"
            reg = lesoes.setdefault(chave, {}).setdefault(lid, [tipo, r.pathology, []])
            reg[2].extend(arquivos(r))

    tarefas = [(k, c, [(lid, t, p, fs) for lid, (t, p, fs) in lesoes.get(k, {}).items()], str(saida))
               for k, c in sorted(completas.items())]
    print(f"{len(tarefas)} mamografias completas únicas; {sum(len(t[2]) for t in tarefas)} lesões.")

    todas, avisos = [], []
    with ProcessPoolExecutor(args.trabalhadores) as ex:
        for i, (linhas, aviso) in enumerate(ex.map(processar, tarefas, chunksize=4), 1):
            todas.extend(linhas)
            if aviso:
                avisos.append(aviso)
            if i % 200 == 0:
                print(f"   {i}/{len(tarefas)}", flush=True)

    out = pd.DataFrame(todas)
    out["divisao"] = np.where(out.chave.str.extract(r"P_(\d+)_")[0].isin(pacientes_teste), "teste", "treino")
    out.to_csv(saida / "anotacoes.csv", index=False)
    (saida / "avisos.txt").write_text("\n".join(avisos))
    img = out.drop_duplicates("chave")
    print(f"Imagens: {len(img)} (treino {sum(img.divisao == 'treino')}, teste {sum(img.divisao == 'teste')})")
    print(f"Caixas: {out.lesao.astype(bool).sum()} | avisos: {len(avisos)} (ver avisos.txt)")


if __name__ == "__main__":
    main()
