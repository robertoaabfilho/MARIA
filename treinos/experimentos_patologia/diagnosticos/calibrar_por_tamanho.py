"""
================================================================================
 RECALIBRAÇÃO POR TAMANHO — quanto se resolve SEM retreinar? (usa oof_predicoes.csv)
================================================================================
O diagnóstico mostrou que o limiar fixo 0,5 age como um limiar diferente por
tamanho de recorte (poucos cânceres pequenos detectados, muitos falsos positivos
nos grandes). Aqui se ajusta, em validação cruzada AGRUPADA POR PACIENTE sobre as
predições out-of-fold, uma regressão logística com:
    (A) só logit(p)                    -> controle (recalibração simples)
    (B) logit(p) + log(área)           -> corrige o viés de tamanho
    (C) B + interação logit(p)*log(área)
e compara com a predição original. Nada é treinado na imagem; o teste oficial
NÃO é usado.

Como rodar:
    python3 calibrar_por_tamanho.py
================================================================================
"""
import argparse
import csv

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold


def carregar(caminho):
    with open(caminho, newline="", encoding="utf-8") as f:
        L = list(csv.DictReader(f))
    y = np.array([int(l["y_patologia"]) for l in L])
    p = np.array([float(l["p_maligno"]) for l in L])
    area = np.array([float(l["area_px"]) for l in L])
    grupos = np.array([l["paciente"] for l in L])
    return y, p, area, grupos


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def atributos(p, area, variante):
    z = logit(p)
    la = np.log(np.maximum(area, 1.0))
    la = (la - 11.5) / 1.0  # centraliza (valor típico de log-área)
    if variante == "A":
        return z.reshape(-1, 1)
    if variante == "B":
        return np.column_stack([z, la])
    return np.column_stack([z, la, z * la])


def cv_calibrado(y, p, area, grupos, variante, n_folds=5):
    saida = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=n_folds).split(p, y, groups=grupos):
        m = LogisticRegression(C=1.0, max_iter=1000)
        m.fit(atributos(p[tr], area[tr], variante), y[tr])
        saida[te] = m.predict_proba(atributos(p[te], area[te], variante))[:, 1]
    return saida


def metricas(y, p, limiar=0.5):
    pred = p >= limiar
    tp = int((pred & (y == 1)).sum()); fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum()); fp = int((pred & (y == 0)).sum())
    n = len(y)
    return {
        "acc": (tp + tn) / n,
        "auc": roc_auc_score(y, p) if len(set(y.tolist())) == 2 else float("nan"),
        "sens": tp / (tp + fn) if tp + fn else float("nan"),
        "espec": tn / (tn + fp) if tn + fp else float("nan"),
    }


def linha(nome, m):
    return (f"   {nome:<34} acc={m['acc']*100:5.1f}%  AUC={m['auc']:.3f}  "
            f"sens={m['sens']*100:5.1f}%  espec={m['espec']*100:5.1f}%")


def por_tercil(y, p, area, nome):
    ok = area > 0
    cortes = np.quantile(area[ok], [1 / 3, 2 / 3])
    faixas = [("pequenos", ok & (area <= cortes[0])),
              ("médios", ok & (area > cortes[0]) & (area <= cortes[1])),
              ("grandes", ok & (area > cortes[1]))]
    partes = []
    for fx, m in faixas:
        mm = metricas(y[m], p[m])
        partes.append(f"{fx}: sens {mm['sens']*100:4.1f}% / espec {mm['espec']*100:4.1f}%")
    print(f"   {nome:<34} " + " | ".join(partes))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="oof_predicoes.csv")
    a = ap.parse_args()
    y, p, area, grupos = carregar(a.csv)

    print("=" * 100)
    print("RECALIBRAÇÃO POR TAMANHO (CV agrupada por paciente sobre as predições out-of-fold)")
    print("=" * 100)
    print(linha("original (limiar 0,5)", metricas(y, p)))
    resultados = {"original": p}
    for var, nome in (("A", "A) só logit(p) [controle]"),
                      ("B", "B) logit(p) + log(área)"),
                      ("C", "C) B + interação")):
        pc = cv_calibrado(y, p, area, grupos, var)
        resultados[nome] = pc
        print(linha(nome, metricas(y, pc)))

    print("\nSensibilidade/especificidade por tercil de tamanho (limiar 0,5):")
    por_tercil(y, p, area, "original")
    for nome, pc in resultados.items():
        if nome != "original":
            por_tercil(y, pc, area, nome)

    print("\nComo ler:")
    print("  - A é o controle: se A já melhora, o ganho é só de calibração, não de tamanho.")
    print("  - Se B/C subirem AUC e equilibrarem sens/espec entre tercis, o tamanho como entrada explícita")
    print("    (H8) tem valor, e o v2 deve incluí-lo.")
    print("  - Se nada muda, o atalho é só sintoma; o ganho virá de resolução/escala, não de recalibrar.")
    print("  - Limitação: o limiar/tamanho ajustados aqui são em dados de treino; é diagnóstico, não resultado final.")
    print("=" * 100)


if __name__ == "__main__":
    main()
