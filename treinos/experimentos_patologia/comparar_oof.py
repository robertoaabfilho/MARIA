"""
Compara, nas MESMAS imagens e dobras, os modelos de patologia usando as predições out-of-fold (OOF):
  - ResNet-50 atual (oof_predicoes.csv)         - MARIA v2 (oof_v2.csv)
  - Mammo-CLIP ajuste fino (kfold_mammoclip_b2_ajuste/oof.csv)
  - médias (ensembles) dessas probabilidades
Mostra acurácia, AUC, sensibilidade nos recortes pequenos e, o mais importante, a diferença com
INTERVALO DE CONFIANÇA por bootstrap pareado POR PACIENTE (para saber se a melhora é maior que o ruído).
Não usa o teste oficial.

    python3 comparar_oof.py
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

PASTA = Path(__file__).resolve().parent


def ler(caminho):
    with open(caminho, newline="", encoding="utf-8") as f:
        return {l["caminho"]: l for l in csv.DictReader(f)}


def acc(y, p, t=0.5):
    return float(((p >= t).astype(int) == y).mean())


def sens_pequenos(y, p, pequeno):
    m = pequeno & (y == 1)
    return float((p[m] >= 0.5).mean()) if m.sum() else float("nan")


def resumo(nome, y, p, dobras, pequeno):
    por_dobra = [acc(y[dobras == k], p[dobras == k]) for k in sorted(set(dobras.tolist()))]
    print(f"   {nome:<34} acc {acc(y, p) * 100:5.1f}%  AUC {roc_auc_score(y, p):.3f}  "
          f"sens(pequenos) {sens_pequenos(y, p, pequeno) * 100:5.1f}%  | acc por dobra: "
          + " ".join(f"{a * 100:4.1f}" for a in por_dobra))


def bootstrap_pareado(y, pa, pb, pacientes, n=2000, semente=0):
    """Diferença B - A (acurácia e AUC) reamostrando PACIENTES com reposição."""
    rng = np.random.default_rng(semente)
    ids = np.unique(pacientes)
    indices = {i: np.where(pacientes == i)[0] for i in ids}
    d_acc, d_auc = [], []
    for _ in range(n):
        sel = rng.choice(ids, size=len(ids), replace=True)
        idx = np.concatenate([indices[i] for i in sel])
        yy = y[idx]
        if len(set(yy.tolist())) < 2:
            continue
        d_acc.append(acc(yy, pb[idx]) - acc(yy, pa[idx]))
        d_auc.append(roc_auc_score(yy, pb[idx]) - roc_auc_score(yy, pa[idx]))
    return np.percentile(d_acc, [2.5, 97.5]), np.percentile(d_auc, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resnet", default=str(PASTA / "oof_predicoes.csv"))
    ap.add_argument("--v2", default=str(PASTA / "oof_v2.csv"))
    ap.add_argument("--mammoclip", default=str(PASTA / "kfold_mammoclip_b2_ajuste" / "oof.csv"))
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()

    dados = {"ResNet-50 atual": ler(args.resnet), "MARIA v2": ler(args.v2), "Mammo-CLIP ajuste": ler(args.mammoclip)}
    comuns = set.intersection(*[set(d) for d in dados.values()])
    print(f"Imagens em comum nos três arquivos: {len(comuns)}")
    chaves = sorted(comuns)
    ref = dados["Mammo-CLIP ajuste"]
    y = np.array([int(ref[k]["y_patologia"]) for k in chaves])
    pac = np.array([ref[k]["paciente"] for k in chaves])
    dob = np.array([int(ref[k]["dobra"]) for k in chaves])
    area = np.array([float(ref[k]["area_px"]) for k in chaves])
    pequeno = area <= np.quantile(area[area > 0], 1 / 3)
    P = {nome: np.array([float(d[k]["p_maligno"]) for k in chaves]) for nome, d in dados.items()}
    P["Mammo-CLIP + v2 (média)"] = (P["Mammo-CLIP ajuste"] + P["MARIA v2"]) / 2
    P["Mammo-CLIP + v2 + ResNet (média)"] = (P["Mammo-CLIP ajuste"] + P["MARIA v2"] + P["ResNet-50 atual"]) / 3

    print("\n" + "=" * 100)
    print("OUT-OF-FOLD, mesmas imagens (limiar 0,5)")
    print("=" * 100)
    for nome, p in P.items():
        resumo(nome, y, p, dob, pequeno)

    print("\nDiferença com IC 95% (bootstrap pareado por paciente; se o IC inclui 0, não dá para afirmar melhora):")
    for a, b in [("MARIA v2", "Mammo-CLIP ajuste"), ("ResNet-50 atual", "Mammo-CLIP ajuste"),
                 ("Mammo-CLIP ajuste", "Mammo-CLIP + v2 (média)"),
                 ("Mammo-CLIP ajuste", "Mammo-CLIP + v2 + ResNet (média)")]:
        ia, iu = bootstrap_pareado(y, P[a], P[b], pac, args.n_boot)
        print(f"   {b} − {a}:  Δacc {(acc(y, P[b]) - acc(y, P[a])) * 100:+.2f} pts [{ia[0] * 100:+.2f}; {ia[1] * 100:+.2f}]"
              f"   ΔAUC {roc_auc_score(y, P[b]) - roc_auc_score(y, P[a]):+.4f} [{iu[0]:+.4f}; {iu[1]:+.4f}]")
    print("=" * 100)


if __name__ == "__main__":
    main()
