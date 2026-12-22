"""
Conferência do híbrido GMIC + MARIA no CDD-CESM (mamografias digitais de baixa energia, Egito), com tudo CONGELADO:
a ponte modelo/gmic_maria.py (a mesma do MARIA) e a calibração do híbrido escolhida no CMMD (calibracao.json ->
"hibrido_gmic"). Nada é ajustado aqui.

Etapa 0: a ponte reproduz o GMIC do teste no CMMD? (40 imagens do CMMD, mesma P esperada; e o lado da parede
         detectado bate com o ImageLaterality do DICOM.)
Etapa 1: GMIC em todas as imagens DM do CDD-CESM (vista verdadeira CC/MLO).
Etapa 2: por mama (paciente + lado; maligna se alguma imagem é maligna):
   - MARIA = previsões LIMPAS que já existiam (experimentos_patologia/externo_predicoes.csv): o modelo de recorte
     ANTERIOR (só CBIS, antes de treinar com o CDD) + o contexto (só CBIS), nas caixas do radiologista; máxima por
     mama. O modelo de recorte em uso foi treinado com o CDD e o detector também -> não servem para esta conferência.
   - comparação MARIA × GMIC × híbrido nas mamas COM lesão (benigna × maligna) + bootstrap por paciente;
   - GMIC sozinho em todas as mamas (normal + benigna × maligna);
   - prioridade alta do híbrido com o limite do CMMD.
Saída: resultados/cdd_gmic_por_imagem.csv, cdd_hibrido_por_mama.csv, cdd_relatorio.json.
Uso: python3 avaliar_hibrido_cdd.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

MARIA = Path.home() / "MARIA/MARIA/modelo"
sys.path.insert(0, str(MARIA))
import gmic_maria as G  # noqa: E402

AQUI = Path(__file__).resolve().parent
SAIDA = AQUI / "resultados"
CDD = Path.home() / "MARIA/dados/cdd_cesm"
PASTA_IMG = CDD / "imagens/Low energy images of CDD-CESM/Low energy images of CDD-CESM"
PRED_ANTIGAS = Path.home() / "MARIA/treinos/experimentos_patologia/externo_predicoes.csv"


def logit(p, eps):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


def escore_hibrido(p_gmic, p_maria, c):
    z = ((logit(p_gmic, c["eps"]) - c["gmic_media"]) / c["gmic_desvio"]
         + (logit(p_maria, c["eps"]) - c["maria_media"]) / c["maria_desvio"]) / 2
    return 1 / (1 + np.exp(-(c["a"] * z + c["b"])))


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = G.GMIC(dev)
    rel = {}

    # ---- etapa 0: a ponte reproduz o teste do CMMD?
    ref = pd.read_csv(SAIDA / "gmic_por_imagem.csv").sample(40, random_state=1)
    dif, lado_ok = [], 0
    for _, r in ref.iterrows():
        d = pydicom.dcmread(Path.home() / "MARIA/dados/cmmd/imagens" / r.paciente / r.imagem)
        arr = d.pixel_array.astype(np.float32)
        lado_ok += G.parede_a_direita(arr) == (str(d.ImageLaterality).upper() == "R")
        dif.append(g.prever(arr, "CC", com_mapa=False)[0] - r.p_maligno)
    rel["ponte_cmmd"] = {"imagens": 40, "lado_certo": int(lado_ok), "dif_max": float(np.abs(dif).max()),
                         "dif_media": float(np.mean(np.abs(dif)))}
    print("etapa 0:", rel["ponte_cmmd"], flush=True)

    # ---- etapa 1: GMIC no CDD-CESM (DM)
    ann = pd.read_excel(CDD / "Radiology-manual-annotations.xlsx", sheet_name="all")
    ann["Image_name"] = ann.Image_name.astype(str).str.strip()
    ann = ann[ann.Type.astype(str).str.strip() == "DM"].copy()
    ann["mama"] = "P" + ann.Patient_ID.astype(str) + "_" + ann.Side.astype(str).str.strip()
    ann["classe"] = ann["Pathology Classification/ Follow up"].astype(str).str.strip()
    t0, linhas = time.time(), []
    for i, r in enumerate(ann.itertuples(), 1):
        arq = PASTA_IMG / f"{r.Image_name}.jpg"
        if not arq.is_file():
            continue
        arr = np.asarray(Image.open(arq).convert("L")).astype(np.float32)
        try:
            p, s, _ = g.prever(arr, str(r.View).strip(), com_mapa=False)
        except Exception as e:
            print(f"   falha {arq.name}: {e}")
            continue
        linhas.append({"imagem": r.Image_name, "mama": r.mama, "paciente": r.Patient_ID, "vista": str(r.View).strip(),
                       "classe": r.classe, "lado_certo": G.parede_a_direita(arr) == (r.Side.strip() == "R"),
                       "p_gmic": p, "desvio_gmic": s})
        if i % 200 == 0:
            print(f"   {i}/{len(ann)} | {(time.time() - t0) / 60:.1f} min", flush=True)
    im = pd.DataFrame(linhas)
    im.to_csv(SAIDA / "cdd_gmic_por_imagem.csv", index=False)
    rel["imagens"] = {"n": len(im), "lado_detectado_certo": float(im.lado_certo.mean())}

    # ---- etapa 2: por mama
    mama = im.groupby("mama").agg(paciente=("paciente", "first"), p_gmic=("p_gmic", "mean"),
                                  maligna=("classe", lambda c: int((c == "Malignant").any())),
                                  com_lesao=("classe", lambda c: int((c != "Normal").any())))
    ant = pd.read_csv(PRED_ANTIGAS)
    ant["mama"] = ant.caminho.map(lambda c: "_".join(Path(c).stem.split("_")[:2]))
    ant["p_maria"] = ant[["p_recorte", "p_contexto"]].mean(axis=1)
    mama["p_maria"] = ant.groupby("mama").p_maria.max()
    cfg = json.loads((MARIA / "calibracao.json").read_text(encoding="utf-8"))["hibrido_gmic"]
    les = mama[mama.p_maria.notna()].copy()
    les["escore"] = escore_hibrido(les.p_gmic, les.p_maria, cfg)
    les.to_csv(SAIDA / "cdd_hibrido_por_mama.csv")
    y, grupos = les.maligna.to_numpy(), les.paciente.to_numpy()

    def boot(p, p2=None, n=2000):
        rng, uni = np.random.default_rng(0), np.unique(grupos)
        idx = {u: np.where(grupos == u)[0] for u in uni}
        v = []
        for _ in range(n):
            s = np.concatenate([idx[u] for u in rng.choice(uni, len(uni))])
            if len(np.unique(y[s])) < 2:
                continue
            a = roc_auc_score(y[s], p[s])
            v.append(a if p2 is None else roc_auc_score(y[s], p2[s]) - a)
        base = roc_auc_score(y, p) if p2 is None else roc_auc_score(y, p2) - roc_auc_score(y, p)
        return [round(float(base), 4), round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]

    rel["mamas_com_lesao"] = {"n": len(les), "malignas": int(y.sum()),
                              "MARIA (anterior, caixas do radiologista)": boot(les.p_maria.to_numpy()),
                              "GMIC": boot(les.p_gmic.to_numpy()), "híbrido": boot(les.escore.to_numpy()),
                              "híbrido − MARIA": boot(les.p_maria.to_numpy(), les.escore.to_numpy()),
                              "híbrido − GMIC": boot(les.p_gmic.to_numpy(), les.escore.to_numpy())}
    s = les.escore.to_numpy()
    rel["mamas_com_lesao"]["prioridade_alta_hibrido"] = {
        "limite": cfg["alta"], "sens": round(float((s[y == 1] >= cfg["alta"]).mean()), 3),
        "esp": round(float((s[y == 0] < cfg["alta"]).mean()), 3)}
    rel["todas_as_mamas_GMIC"] = {"n": len(mama), "malignas": int(mama.maligna.sum()),
                                  "normais": int((1 - mama.com_lesao).sum()),
                                  "auc": round(float(roc_auc_score(mama.maligna, mama.p_gmic)), 4)}
    (SAIDA / "cdd_relatorio.json").write_text(json.dumps(rel, indent=1, ensure_ascii=False), encoding="utf-8")
    arq_d = MARIA / "desempenho.json"                    # para a página "Sobre o modelo" do dashboard
    D = json.loads(arq_d.read_text(encoding="utf-8"))
    D.setdefault("hibrido_gmic", {})["cdd"] = rel["mamas_com_lesao"] | {"todas_as_mamas_GMIC": rel["todas_as_mamas_GMIC"]}
    arq_d.write_text(json.dumps(D, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rel, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
