#!/usr/bin/env python3
"""
VALIDAÇÃO EXTERNA (CDD-CESM): recorte x contexto, mesmas lesões, mesmos pacientes.

Critério definido ANTES de olhar o resultado (decisão de adotar o contexto):
  ANÁLISE PRIMÁRIA: lesões (massa/calcificação) que CABEM na janela padrão do treino (a janela não precisa crescer).
  Adota se ΔAUC (contexto − recorte) > 0 com IC95% (bootstrap por paciente) excluindo 0.
  Secundárias (só descritivas): todas as lesões; só imagens com uma região.
  AUC é o desfecho principal: a mudança de base desloca a calibração, então a acurácia no limiar 0,5 é só informativa.

Uso (após treinar os dois ensembles e gerar os .npz com preparar_cddcesm.py):
  python3 avaliar_externo.py \
     --pesos_recorte kfold_mc_recorte_512_final --dados_recorte cddcesm_recorte_100um.npz \
     --pesos_contexto kfold_mc_contexto_512_final --dados_contexto cddcesm_contexto_100um.npz

Sensibilidade ao tamanho do pixel: rode de novo com os .npz de outro --pitch_um e reporte TODAS as linhas.
"""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.metrics import roc_auc_score

PASTA = Path(__file__).resolve().parent
for cand in (PASTA / "modelo", PASTA):
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))


def carregar_ensemble(pasta, device, T, n_folds=5):
    modelos = []
    for k in range(1, n_folds + 1):
        arq = Path(pasta) / f"modelo_dobra_{k}.pth"
        if not arq.is_file():
            raise SystemExit(f"❌ Falta {arq}")
        m = T.criar_modelo(SimpleNamespace(variante="b2", dropout=0.0, pesos=None), device, com_pesos=False)
        m.load_state_dict(__import__("torch").load(arq, map_location=device))
        modelos.append(m.eval())
    return modelos


def prever_ensemble(modelos, X, device, T):
    return np.mean([T.prever_norm(m, X, device, "imagenet", tta=True) for m in modelos], axis=0)


def metricas(y, p, limiar=0.5):
    pred = p >= limiar
    return {"acc": float((pred == y).mean()), "auc": float(roc_auc_score(y, p)),
            "sens": float(pred[y == 1].mean()), "espec": float((~pred[y == 0]).mean())}


def bootstrap(y, pac, preds, n=2000, semente=0):
    rng = np.random.default_rng(semente)
    unicos = np.unique(pac)
    idx_por = {p: np.where(pac == p)[0] for p in unicos}
    saida = {k: [] for k in preds}
    for _ in range(n):
        esc = rng.choice(unicos, size=len(unicos), replace=True)
        idx = np.concatenate([idx_por[p] for p in esc])
        if len(set(y[idx].tolist())) < 2:
            continue
        for k, v in preds.items():
            saida[k].append(roc_auc_score(y[idx], v[idx]))
    return {k: np.array(v) for k, v in saida.items()}


def ic(v):
    return np.percentile(v, [2.5, 97.5])


def relatorio(nome, y, pac, p_rec, p_ctx, n_boot):
    preds = {"recorte": p_rec, "contexto": p_ctx}
    bs = bootstrap(y, pac, preds, n_boot)
    print(f"\n--- {nome}: n={len(y)} lesões | pacientes {len(set(pac.tolist()))} | malignas {int(y.sum())} "
          f"({y.mean() * 100:.1f}%) | baseline {max(y.mean(), 1 - y.mean()) * 100:.1f}% ---")
    print(f"{'modelo':<10}{'AUC':>7}   IC95%              acc@0,5   sens    espec")
    for k, p in preds.items():
        m = metricas(y, p)
        lo, hi = ic(bs[k])
        print(f"{k:<10}{m['auc']:>7.3f}   [{lo:.3f}; {hi:.3f}]   {m['acc'] * 100:6.1f}%  {m['sens'] * 100:5.1f}%  {m['espec'] * 100:5.1f}%")
    d = bs["contexto"] - bs["recorte"]
    lo, hi = ic(d)
    dauc = roc_auc_score(y, p_ctx) - roc_auc_score(y, p_rec)
    veredito = ("contexto MELHOR (IC exclui 0)" if lo > 0 else
                "contexto PIOR (IC exclui 0)" if hi < 0 else "sem diferença demonstrável (IC inclui 0)")
    print(f"ΔAUC (contexto − recorte) = {dauc:+.3f}  IC95% [{lo:+.3f}; {hi:+.3f}]  -> {veredito}")
    return dauc, lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pesos_recorte", required=True)
    ap.add_argument("--pesos_contexto", required=True)
    ap.add_argument("--dados_recorte", required=True)
    ap.add_argument("--dados_contexto", required=True)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--saida_csv", default="externo_predicoes.csv")
    args = ap.parse_args()

    import torch
    import treinar_patologia_mammoclip as T

    zr, zc = np.load(args.dados_recorte, allow_pickle=True), np.load(args.dados_contexto, allow_pickle=True)
    if zr["caminhos"].tolist() != zc["caminhos"].tolist():
        raise SystemExit("❌ Os dois .npz não têm as mesmas lesões na mesma ordem (gere os dois com o mesmo preparar_cddcesm.py).")
    y, pac, n_reg = zr["y_pat"].astype(int), zr["pac"], zr["n_regioes"] if "n_regioes" in zr.files else np.ones(len(zr["y_pat"]))
    if len(set(y.tolist())) < 2:
        raise SystemExit("❌ Só uma classe nos dados externos.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  {device} | {len(y)} lesões externas")
    p_rec = prever_ensemble(carregar_ensemble(args.pesos_recorte, device, T), zr["X"], device, T)
    p_ctx = prever_ensemble(carregar_ensemble(args.pesos_contexto, device, T), zc["X"], device, T)

    with open(args.saida_csv, "w", encoding="utf-8") as f:
        f.write("caminho,paciente,y_pat,n_regioes,p_recorte,p_contexto\n")
        for i in range(len(y)):
            f.write(f"{zr['caminhos'][i]},{pac[i]},{y[i]},{int(n_reg[i])},{p_rec[i]:.5f},{p_ctx[i]:.5f}\n")

    print("\n" + "=" * 90)
    cabe = zr["cabe_janela"].astype(bool) if "cabe_janela" in zr.files else np.ones(len(y), dtype=bool)
    if 20 < cabe.sum() and len(set(y[cabe].tolist())) == 2:
        relatorio("PRIMÁRIA — lesões que cabem na janela padrão", y[cabe], pac[cabe], p_rec[cabe], p_ctx[cabe], args.n_boot)
    relatorio("SECUNDÁRIA — TODAS AS LESÕES", y, pac, p_rec, p_ctx, args.n_boot)
    uma = n_reg == 1
    if 20 < uma.sum() < len(y) and len(set(y[uma].tolist())) == 2:
        relatorio("SECUNDÁRIA — só imagens com uma região (rótulo sem ambiguidade)", y[uma], pac[uma], p_rec[uma], p_ctx[uma], args.n_boot)
    print("=" * 90)
    print("Lembrete: o critério era ΔAUC > 0 com IC excluindo 0. Se o IC incluir 0, o contexto NÃO é adotado como melhor;")
    print("AUC baixa para os dois modelos indica diferença de domínio (escala do pixel, fabricante), não só do contexto.")


if __name__ == "__main__":
    main()
