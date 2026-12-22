"""
Acrescenta o CDD-CESM (TCIA, DOI 10.7937/29kw-ae92, CC BY 4.0) ao conjunto de DETECÇÃO.

Usa só as imagens de BAIXA ENERGIA ("DM" = mamografia digital comum):
  - Normal          -> imagem SEM lesão (exemplo negativo; mede falso positivo em exame normal)
  - Benign/Malignant com contorno -> uma caixa por região desenhada (polígono, elipse ou círculo)
  - Imagens ambíguas (normal com contorno, ou lesão sem contorno) ficam de fora.

Divisão por PACIENTE: --frac_teste dos pacientes vão para o teste (padrão 40%), o resto para o treino.
Mesmo pré-processamento do CBIS-DDSM: percentis 1-99, lado maior 1536 px.

Uso:  python3 preparar_cddcesm_deteccao.py [--cdd ~/MARIA/dados/cdd_cesm] [--saida ~/MARIA/dados/preparados/deteccao]
Saída: <saida>/imagens/CDD_<imagem>.png  e  <saida>/anotacoes_cdd.csv  (mesmas colunas do anotacoes.csv + fonte)
"""
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

LADO = 1536
COL_PAT = "Pathology Classification/ Follow up"


def normalizar(arr):
    arr = arr.astype(np.float32)
    lo, hi = np.percentile(arr, [1, 99])
    if hi <= lo:
        lo, hi = float(arr.min()), float(arr.max())
    if hi <= lo:
        return np.zeros(arr.shape, np.uint8)
    return (np.clip((arr - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def caixa_da_regiao(forma):
    n = forma.get("name")
    if n in ("polygon", "polyline"):
        xs, ys = forma["all_points_x"], forma["all_points_y"]
        return min(xs), min(ys), max(xs), max(ys)
    if n == "ellipse":
        cx, cy, rx, ry = forma["cx"], forma["cy"], forma["rx"], forma["ry"]
        return cx - rx, cy - ry, cx + rx, cy + ry
    if n == "circle":
        cx, cy, r = forma["cx"], forma["cy"], forma["r"]
        return cx - r, cy - r, cx + r, cy + r
    if n == "rect":
        return forma["x"], forma["y"], forma["x"] + forma["width"], forma["y"] + forma["height"]
    return None   # "point": sem extensão


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cdd", default=os.path.expanduser("~/MARIA/dados/cdd_cesm"))
    ap.add_argument("--saida", default=os.path.expanduser("~/MARIA/dados/preparados/deteccao"))
    ap.add_argument("--frac_teste", type=float, default=0.4)
    ap.add_argument("--semente", type=int, default=42)
    args = ap.parse_args()
    cdd, saida = Path(args.cdd), Path(args.saida)
    (saida / "imagens").mkdir(parents=True, exist_ok=True)

    anot = pd.read_excel(cdd / "Radiology-manual-annotations.xlsx", sheet_name="all")
    anot = anot[anot.Type == "DM"].copy()
    anot["nome"] = anot.Image_name.str.strip()
    seg = pd.read_csv(cdd / "Radiology_hand_drawn_segmentations_v2.csv")
    seg["nome"] = seg["#filename"].str.strip().str.replace(".jpg", "", regex=False)
    seg = seg[seg.nome.str.contains("_DM_")]
    regioes = {}
    for r in seg.itertuples():
        try:
            c = caixa_da_regiao(json.loads(r.region_shape_attributes))
        except Exception:
            c = None
        if c is not None:
            regioes.setdefault(r.nome, []).append(c)

    arquivos = {p.stem: p for p in cdd.rglob("*_DM_*.jpg")}
    pacientes = sorted(anot.Patient_ID.astype(str).unique())
    random.Random(args.semente).shuffle(pacientes)
    pac_teste = set(pacientes[: round(len(pacientes) * args.frac_teste)])

    linhas, pulados = [], {"sem arquivo": 0, "normal com contorno": 0, "lesão sem contorno": 0}
    for r in anot.drop_duplicates("nome").itertuples():
        nome, pat = r.nome, str(anot.loc[r.Index, COL_PAT]).strip()
        if nome not in arquivos:
            pulados["sem arquivo"] += 1
            continue
        caixas = regioes.get(nome, [])
        if pat == "Normal" and caixas:
            pulados["normal com contorno"] += 1
            continue
        if pat != "Normal" and not caixas:
            pulados["lesão sem contorno"] += 1
            continue
        img = np.asarray(Image.open(arquivos[nome]).convert("L"))
        H, W = img.shape
        fator = LADO / max(H, W)
        nh, nw = round(H * fator), round(W * fator)
        chave = f"CDD_{nome}"
        Image.fromarray(normalizar(img)).resize((nw, nh), Image.LANCZOS).save(saida / "imagens" / f"{chave}.png")
        base = dict(chave=chave, largura=nw, altura=nh, largura_orig=W, altura_orig=H, fonte="cdd_cesm",
                    divisao="teste" if str(r.Patient_ID) in pac_teste else "treino", paciente_cdd=str(r.Patient_ID))
        if pat == "Normal":
            linhas.append(dict(base, lesao="", tipo="", patologia="NORMAL", x0=np.nan, y0=np.nan, x1=np.nan, y1=np.nan))
        for i, (x0, y0, x1, y1) in enumerate(caixas, 1):
            x0, x1 = max(0, x0), min(W, x1)
            y0, y1 = max(0, y0), min(H, y1)
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            linhas.append(dict(base, lesao=f"{chave}_{i}", tipo="cdd", patologia=pat.upper(),
                               x0=x0 * fator, y0=y0 * fator, x1=x1 * fator, y1=y1 * fator))

    out = pd.DataFrame(linhas)
    out.to_csv(saida / "anotacoes_cdd.csv", index=False)
    img = out.drop_duplicates("chave")
    normal = img.patologia == "NORMAL"
    print(f"CDD-CESM: {len(img)} imagens ({normal.sum()} normais, {(~normal).sum()} com lesão), "
          f"{out.x0.notna().sum()} caixas | pulados: {pulados}")
    for d in ("treino", "teste"):
        g = img[img.divisao == d]
        print(f"   {d}: {len(g)} imagens ({(g.patologia == 'NORMAL').sum()} normais)")


if __name__ == "__main__":
    main()
