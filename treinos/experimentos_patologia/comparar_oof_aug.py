"""
Compara variantes de aumento de dados contra uma linha de base, nas MESMAS imagens (out-of-fold),
com bootstrap pareado por paciente. Não usa o teste oficial.

    python3 comparar_oof_aug.py
(padrão: base = kfold_mammoclip_b2_512/oof.csv; candidatas = kfold_mc_aug_*/oof.csv que existirem)
Ou:  python3 comparar_oof_aug.py --base X/oof.csv --cand nome1=A/oof.csv nome2=B/oof.csv
"""
import argparse
import glob
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from comparar_oof import acc, bootstrap_pareado, ler, sens_pequenos

PASTA = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(PASTA / "kfold_mammoclip_b2_512" / "oof.csv"))
    ap.add_argument("--cand", nargs="*", default=None, help="nome=caminho.csv (padrão: kfold_mc_aug_*/oof.csv)")
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()

    cand = {}
    if args.cand:
        for c in args.cand:
            nome, _, caminho = c.partition("=")
            cand[nome] = caminho
    else:
        for c in sorted(glob.glob(str(PASTA / "kfold_mc_aug_*" / "oof.csv"))):
            cand[Path(c).parent.name.replace("kfold_mc_aug_", "")] = c
    if not cand:
        raise SystemExit("Nenhuma candidata encontrada.")

    dados = {"base (aug do v2)": ler(args.base)}
    dados.update({n: ler(c) for n, c in cand.items()})
    comuns = sorted(set.intersection(*[set(d) for d in dados.values()]))
    ref = dados["base (aug do v2)"]
    y = np.array([int(ref[k]["y_patologia"]) for k in comuns])
    pac = np.array([ref[k]["paciente"] for k in comuns])
    dob = np.array([int(ref[k]["dobra"]) for k in comuns])
    area = np.array([float(ref[k]["area_px"]) for k in comuns])
    pequeno = area <= np.quantile(area[area > 0], 1 / 3)
    P = {n: np.array([float(d[k]["p_maligno"]) for k in comuns]) for n, d in dados.items()}
    if len(P) >= 2:   # média de todas as variantes (base + candidatas): diversidade entre treinos
        P["MÉDIA de todas"] = np.mean(list(P.values()), axis=0)

    print(f"Imagens em comum: {len(comuns)}\n" + "=" * 110)
    for n, p in P.items():
        por_dobra = " ".join(f"{acc(y[dob == k], p[dob == k]) * 100:4.1f}" for k in sorted(set(dob.tolist())))
        print(f"   {n:<26} acc {acc(y, p) * 100:5.1f}%  AUC {roc_auc_score(y, p):.3f}  "
              f"sens(pequenos) {sens_pequenos(y, p, pequeno) * 100:5.1f}%  | acc por dobra: {por_dobra}")
    print("\nDiferença contra a base (bootstrap pareado por paciente; IC incluindo 0 = não dá para afirmar melhora):")
    base = P["base (aug do v2)"]
    for n, p in P.items():
        if n == "base (aug do v2)":
            continue
        ia, iu = bootstrap_pareado(y, base, p, pac, args.n_boot)
        melhores = sum(acc(y[dob == k], p[dob == k]) > acc(y[dob == k], base[dob == k]) for k in set(dob.tolist()))
        print(f"   {n:<26} Δacc {(acc(y, p) - acc(y, base)) * 100:+.2f} pts [{ia[0] * 100:+.2f}; {ia[1] * 100:+.2f}]"
              f"   ΔAUC {roc_auc_score(y, p) - roc_auc_score(y, base):+.4f} [{iu[0]:+.4f}; {iu[1]:+.4f}]"
              f"   dobras melhores: {melhores}/5")
    print("=" * 110)
    print("Obs.: o IC mede só o acaso da AMOSTRA. Repetir o mesmo treino com outra semente também varia ~0,5 pt;")
    print("      trate ganhos < 1 ponto como ruído, a menos que o IC exclua o zero e a AUC também suba.")


if __name__ == "__main__":
    main()
