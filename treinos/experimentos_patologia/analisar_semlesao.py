#!/usr/bin/env python3
"""
Teste de atalho do modelo com contexto (versão sem limites arbitrários).

Compara, sobre as MESMAS imagens e com bootstrap por paciente:
  - contexto   : modelo com contexto (lesão visível)
  - semlesao   : modelo treinado/validado com a lesão apagada (só o entorno)
  - so_tamanho : regressão logística só com log(area_px) do recorte (mesmas dobras) = o que o "buraco" já entrega
  - acaso      : AUC 0,5

Perguntas respondidas:
  1) o entorno sozinho (semlesao) é melhor que o acaso?                    -> AUC e IC
  2) semlesao é melhor que só o tamanho da lesão?                          -> Δ AUC e IC (se IC inclui 0, o que sobra é o tamanho do buraco)
  3) quanto da AUC do contexto some sem a lesão?                            -> fração

Uso:
  python3 analisar_semlesao.py --contexto kfold_mc_contexto_512/oof.csv --semlesao kfold_mc_semlesao_512/oof.csv
"""
import argparse
import csv

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def ler(caminho):
    with open(caminho, newline="", encoding="utf-8") as f:
        return {l["caminho"]: l for l in csv.DictReader(f)}


def auc(y, p):
    return roc_auc_score(y, p) if len(set(y.tolist())) == 2 else float("nan")


def boot(y, pac, preds, n=2000, semente=0):
    """Bootstrap por paciente: devolve, para cada modelo, o vetor de AUCs reamostradas."""
    rng = np.random.default_rng(semente)
    unicos = np.unique(pac)
    idx_por = {p: np.where(pac == p)[0] for p in unicos}
    saida = {k: [] for k in preds}
    for _ in range(n):
        escolhidos = rng.choice(unicos, size=len(unicos), replace=True)
        idx = np.concatenate([idx_por[p] for p in escolhidos])
        if len(set(y[idx].tolist())) < 2:
            continue
        for k, v in preds.items():
            saida[k].append(roc_auc_score(y[idx], v[idx]))
    return {k: np.array(v) for k, v in saida.items()}


def ic(v):
    return np.percentile(v, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contexto", required=True, help="oof.csv do modelo com contexto")
    ap.add_argument("--semlesao", required=True, help="oof.csv do modelo com a lesão apagada")
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()

    a, b = ler(args.contexto), ler(args.semlesao)
    comuns = sorted(set(a) & set(b))
    if not comuns:
        raise SystemExit("❌ Nenhuma imagem em comum entre os dois oof.csv.")
    print(f"Imagens em comum: {len(comuns)}")

    y = np.array([int(a[c]["y_patologia"]) for c in comuns])
    pac = np.array([a[c]["paciente"] for c in comuns])
    dobra = np.array([int(b[c]["dobra"]) for c in comuns])
    area = np.array([float(a[c]["area_px"]) for c in comuns])
    p_ctx = np.array([float(a[c]["p_maligno"]) for c in comuns])
    p_sem = np.array([float(b[c]["p_maligno"]) for c in comuns])
    if area.max() <= 0:
        raise SystemExit("❌ area_px zerada no oof.csv: não dá para montar o controle de tamanho.")

    # controle: só o tamanho da lesão, com as mesmas dobras (treina nas outras, prediz na dobra)
    x = np.log1p(area).reshape(-1, 1)
    p_tam = np.zeros(len(y))
    for k in np.unique(dobra):
        te = dobra == k
        clf = LogisticRegression(class_weight="balanced").fit(x[~te], y[~te])
        p_tam[te] = clf.predict_proba(x[te])[:, 1]

    preds = {"contexto": p_ctx, "semlesao": p_sem, "so_tamanho": p_tam}
    bs = boot(y, pac, preds, n=args.n_boot)

    print("\n" + "=" * 92)
    print(f"{'modelo':<14}{'acc':>8}{'AUC':>8}   IC95% da AUC        sens    espec")
    print("-" * 92)
    for nome, p in preds.items():
        pred = (p >= 0.5).astype(int)
        acc = (pred == y).mean() * 100
        sens = (pred[y == 1] == 1).mean() * 100
        espec = (pred[y == 0] == 0).mean() * 100
        lo, hi = ic(bs[nome])
        print(f"{nome:<14}{acc:>7.1f}%{auc(y, p):>8.3f}   [{lo:.3f}; {hi:.3f}]    {sens:5.1f}%  {espec:5.1f}%")
    print(f"baseline (tudo benigno): {(y == 0).mean() * 100:.1f}%")
    print("=" * 92)

    a_ctx, a_sem, a_tam = auc(y, p_ctx), auc(y, p_sem), auc(y, p_tam)

    def delta(n1, n2):
        d = bs[n1] - bs[n2]
        lo, hi = ic(d)
        return float(np.mean(d)), lo, hi

    print("\n1) O entorno sozinho supera o acaso?")
    lo, hi = ic(bs["semlesao"])
    print(f"   AUC sem lesão {a_sem:.3f} [{lo:.3f}; {hi:.3f}] -> "
          f"{'IC exclui 0,5: há sinal no entorno' if lo > 0.5 else 'IC inclui 0,5: sem sinal detectável'}")

    d, lo, hi = delta("semlesao", "so_tamanho")
    print("\n2) O entorno sozinho supera o tamanho da lesão?")
    print(f"   ΔAUC (sem lesão − só tamanho) = {a_sem - a_tam:+.3f}  IC [{lo:+.3f}; {hi:+.3f}] -> "
          f"{'sobra sinal além do tamanho (possível atalho ou contexto legítimo)' if lo > 0 else ('o entorno é PIOR que só o tamanho: nenhum sinal além do buraco' if hi < 0 else 'IC inclui 0: compatível só com o tamanho do buraco')}")

    print("\n3) Quanto do modelo com contexto depende da lesão?")
    ganho = a_ctx - 0.5
    resta = max(a_sem - 0.5, 0.0)
    print(f"   AUC com lesão {a_ctx:.3f} | sem lesão {a_sem:.3f} | só tamanho {a_tam:.3f}")
    print(f"   do ganho acima do acaso, {resta / ganho * 100:.0f}% permanece sem a lesão "
          f"({(1 - resta / ganho) * 100:.0f}% depende da lesão).")

    print("\nLeitura:")
    print(" - Atalho preocupante: semlesao claramente acima de so_tamanho E perto do AUC com lesão.")
    print(" - Contexto saudável: grande queda sem a lesão e semlesao ≈ so_tamanho.")
    print(" - Zona intermediária: sinal além do tamanho, mas bem abaixo do modelo com lesão. Pode ser densidade")
    print("   da mama (legítimo) ou viés da base: só a validação externa (outra base) separa os dois.")


if __name__ == "__main__":
    main()
