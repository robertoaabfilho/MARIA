#!/usr/bin/env python3
"""
OOF LIMPO para os treinos que usaram o teste oficial como --treino_extra.

Problema: alguns pacientes do teste oficial também têm lesões na partição de treino do CBIS-DDSM. Com o teste
oficial no treino de todas as dobras, esses pacientes ficam no treino e na validação ao mesmo tempo (a linha
'em comum' do log), e o OOF fica um pouco otimista.

Solução (sem retreinar): remove da avaliação toda lesão cujo PACIENTE esteja no teste oficial. Compara todos os
modelos listados NAS MESMAS lesões, com bootstrap pareado por paciente, contra o primeiro modelo da lista.

Uso:
  python3 oof_sem_vazamento.py --teste_npz recortes_teste_512_1.00.npz \
     --modelo recorte_antes=kfold_mammoclip_b2_512/oof.csv \
     --modelo recorte_final=kfold_mc_recorte_512_final/oof.csv \
     --modelo contexto_antes=kfold_mc_contexto_512/oof.csv \
     --modelo contexto_final=kfold_mc_contexto_512_final/oof.csv
O primeiro --modelo é a referência (use o treino SEM o teste, que não tem vazamento).
Ensemble: --combinar mc_mais_v2=recorte_final+v2   (média das probabilidades dos modelos nomeados).
"""
import argparse
import csv

import numpy as np
from sklearn.metrics import roc_auc_score


def ler(caminho):
    with open(caminho, newline="", encoding="utf-8") as f:
        return {l["caminho"]: l for l in csv.DictReader(f)}


def metricas(y, p):
    pred = p >= 0.5
    return (float((pred == y).mean()), float(roc_auc_score(y, p)),
            float(pred[y == 1].mean()), float((~pred[y == 0]).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teste_npz", required=True, help="npz do teste oficial (só a chave 'pac' é usada)")
    ap.add_argument("--modelo", action="append", required=True, help="nome=caminho/oof.csv (o 1º é a referência)")
    ap.add_argument("--combinar", action="append", default=[],
                    help="nome=modeloA+modeloB : média das probabilidades de modelos já listados em --modelo (ensemble)")
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()

    pac_teste = set(np.load(args.teste_npz, allow_pickle=True)["pac"].astype(str).tolist())
    modelos = []
    for m in args.modelo:
        nome, arq = m.split("=", 1)
        modelos.append((nome, ler(arq)))

    comuns = sorted(set.intersection(*[set(d) for _n, d in modelos]))
    ref = modelos[0][1]
    pac_all = np.array([ref[c]["paciente"] for c in comuns])
    limpo = np.array([p not in pac_teste for p in pac_all])
    print(f"Imagens em comum: {len(comuns)} | de pacientes que também estão no teste oficial (removidas): "
          f"{int((~limpo).sum())} lesões / {len(set(pac_all[~limpo].tolist()))} pacientes | avaliadas: {int(limpo.sum())}")
    comuns = [c for c, l in zip(comuns, limpo) if l]

    y = np.array([int(ref[c]["y_patologia"]) for c in comuns])
    pac = np.array([ref[c]["paciente"] for c in comuns])
    preds = {n: np.array([float(d[c]["p_maligno"]) for c in comuns]) for n, d in modelos}
    for comb in args.combinar:
        nome, partes = comb.split("=", 1)
        nomes = partes.split("+")
        faltam = [x for x in nomes if x not in preds]
        if faltam:
            raise SystemExit(f"❌ --combinar {comb}: modelo(s) {faltam} não estão em --modelo.")
        preds[nome] = np.mean([preds[x] for x in nomes], axis=0)

    rng = np.random.default_rng(0)
    unicos = np.unique(pac)
    idx_por = {p: np.where(pac == p)[0] for p in unicos}
    bs = {n: [] for n in preds}
    for _ in range(args.n_boot):
        esc = rng.choice(unicos, size=len(unicos), replace=True)
        idx = np.concatenate([idx_por[p] for p in esc])
        if len(set(y[idx].tolist())) < 2:
            continue
        for n, p in preds.items():
            bs[n].append(roc_auc_score(y[idx], p[idx]))
    bs = {n: np.array(v) for n, v in bs.items()}

    print("\n" + "=" * 96)
    print(f"{'modelo':<18}{'acc':>8}{'AUC':>8}{'sens':>8}{'espec':>8}    ΔAUC vs referência [IC95%]")
    print("-" * 96)
    nome0 = modelos[0][0]
    for n, p in preds.items():
        acc, auc, sens, esp = metricas(y, p)
        if n == nome0:
            extra = "(referência)"
        else:
            d = bs[n] - bs[nome0]
            lo, hi = np.percentile(d, [2.5, 97.5])
            extra = f"{auc - roc_auc_score(y, preds[nome0]):+.4f} [{lo:+.4f}; {hi:+.4f}]"
        print(f"{n:<18}{acc * 100:>7.1f}%{auc:>8.3f}{sens * 100:>7.1f}%{esp * 100:>7.1f}%    {extra}")
    print("=" * 96)
    print(f"baseline (tudo benigno): {(y == 0).mean() * 100:.1f}% | lesões: {len(y)} | pacientes: {len(unicos)}")
    print("IC incluindo 0 = não dá para afirmar diferença. Esta é a estimativa SEM vazamento para os treinos com teste extra.")


if __name__ == "__main__":
    main()
