"""
================================================================================
 TESTE DO "ATALHO DE TAMANHO" — usa só o oof_predicoes.csv (não treina nada)
================================================================================
Pergunta: a rede decide benigno/maligno olhando a lesão, ou só pelo tamanho do
recorte (que ela "sente" pela nitidez ao reescalar para 224 px)?

Faz 4 medições com as predições out-of-fold (teste oficial NÃO é usado):
  1. AUC usando SÓ a área do recorte (sem imagem nenhuma): se for alta, o
     tamanho sozinho já explica boa parte da patologia.
  2. Correlação (Spearman) entre p_maligno e a área, DENTRO de cada classe
     verdadeira: se sobe com o tamanho mesmo entre benignos, é atalho.
  3. AUC do modelo dentro de decis de área: se continua alto em faixas
     estreitas, há sinal além do tamanho.
  4. Sensibilidade/especificidade por decil de área.

Como rodar (na pasta do projeto, depois do diagnostico_oof.py):
    python3 diagnostico_tamanho.py
================================================================================
"""
import argparse
import csv

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


def carregar(caminho):
    with open(caminho, newline="", encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    y = np.array([int(l["y_patologia"]) for l in linhas])
    p = np.array([float(l["p_maligno"]) for l in linhas])
    area = np.array([float(l["area_px"]) for l in linhas])
    ach = np.array([int(l["y_achado"]) for l in linhas])
    return y, p, area, ach


def auc_seguro(y, s):
    return roc_auc_score(y, s) if len(set(y.tolist())) == 2 else float("nan")


def analisar(y, p, area, ach):
    ok = area > 0
    y, p, area, ach = y[ok], p[ok], area[ok], ach[ok]
    la = np.log(area)
    res = {}

    res["auc_modelo"] = auc_seguro(y, p)
    res["auc_so_area"] = auc_seguro(y, la)
    res["auc_so_area_massa"] = auc_seguro(y[ach == 0], la[ach == 0])
    res["auc_so_area_calc"] = auc_seguro(y[ach == 1], la[ach == 1])

    res["spearman"] = {}
    for classe, nome in ((0, "benignos"), (1, "malignos")):
        m = y == classe
        rho, pv = spearmanr(la[m], p[m])
        res["spearman"][nome] = (float(rho), float(pv), int(m.sum()))

    cortes = np.quantile(la, np.linspace(0, 1, 11))
    decis = []
    for i in range(10):
        lo, hi = cortes[i], cortes[i + 1]
        m = (la >= lo) & ((la <= hi) if i == 9 else (la < hi))
        yy, pp = y[m], p[m]
        pred = pp >= 0.5
        tp = int(((pred) & (yy == 1)).sum()); fn = int(((~pred) & (yy == 1)).sum())
        tn = int(((~pred) & (yy == 0)).sum()); fp = int(((pred) & (yy == 0)).sum())
        decis.append({
            "decil": i + 1, "n": int(m.sum()),
            "lado_medio_px": float(np.sqrt(np.exp((lo + hi) / 2))),
            "pct_maligno": float(yy.mean() * 100),
            "auc": auc_seguro(yy, pp),
            "sens": tp / (tp + fn) if tp + fn else float("nan"),
            "espec": tn / (tn + fp) if tn + fp else float("nan"),
        })
    res["decis"] = decis
    return res


def imprimir(res):
    print("=" * 84)
    print("1) Quanto o TAMANHO SOZINHO explica (AUC usando só a área do recorte)")
    print(f"   modelo (imagem)  : AUC {res['auc_modelo']:.3f}")
    print(f"   só área (todos)  : AUC {res['auc_so_area']:.3f}")
    print(f"   só área (massas) : AUC {res['auc_so_area_massa']:.3f}")
    print(f"   só área (calc.)  : AUC {res['auc_so_area_calc']:.3f}")
    print("\n2) Correlação entre p_maligno e área DENTRO de cada classe verdadeira")
    for nome, (rho, pv, n) in res["spearman"].items():
        print(f"   {nome:<9} n={n:<5} Spearman={rho:+.3f} (p={pv:.1e})")
    print("\n3) e 4) Desempenho por decil de área (do menor para o maior recorte)")
    print("   decil    n   lado~px   %maligno    AUC    sens   espec")
    for d in res["decis"]:
        print(f"   {d['decil']:>4} {d['n']:>5} {d['lado_medio_px']:>8.0f} {d['pct_maligno']:>9.1f}% "
              f"{d['auc']:>6.3f} {d['sens']*100:>6.1f}% {d['espec']*100:>6.1f}%")
    print("=" * 84)
    print("Como ler:")
    print("  - Se 'só área' tiver AUC ~0,6-0,65 e o modelo 0,80: há sinal real além do tamanho.")
    print("  - Spearman positivo e relevante (> ~0,3) DENTRO da mesma classe = o modelo usa o tamanho/nitidez.")
    print("  - AUC por decil ~0,75-0,80 = o modelo discrimina mesmo comparando lesões do mesmo tamanho;")
    print("    AUC por decil perto de 0,6 = o desempenho global vinha do tamanho.")
    print("  - Sensibilidade baixa nos primeiros decis = cânceres pequenos sendo perdidos.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="oof_predicoes.csv")
    a = ap.parse_args()
    y, p, area, ach = carregar(a.csv)
    imprimir(analisar(y, p, area, ach))


if __name__ == "__main__":
    main()
