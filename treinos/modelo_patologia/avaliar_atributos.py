"""
Compara o treino com atributos auxiliares ("atributos") com o controle (mesmo treino, sem atributos) e com o
modelo EM USO, de duas formas:
  1) CBIS-DDSM, previsões fora-da-dobra (mesmas dobras), SEM os pacientes do teste oficial (que entram no
     treino de todas as dobras) — bootstrap pareado por paciente;
  2) CDD-CESM (externo: digital, outro país), ensemble das 5 redes de cada treino, como no maria.py.

Critério para adotar (decidido ANTES de ver o resultado):
  - ΔAUC fora-da-dobra (atributos − controle) com IC 95% acima de 0, e melhora em >= 4 das 5 dobras;
  - no CDD-CESM, ΔAUC (atributos − em uso) >= −0,005 (não pode piorar fora da base de treino).
Uso:  python3 avaliar_atributos.py [--sem_cdd]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

AQUI = Path(__file__).resolve().parent
H = Path.home()
RES = AQUI / "resultados"
EM_USO_OOF = H / "MARIA/treinos/experimentos_patologia/kfold_mc_recorte_512_final/oof.csv"
EM_USO_PESOS = [H / f"MARIA/MARIA/modelo/modelo_patologia/mammoclip512_dobra_{k}.pth" for k in range(1, 6)]


def ler_oof(arq):
    o = pd.read_csv(arq)
    teste = set(pd.concat([pd.read_csv(H / f"CBIS_DDSM/{t}_case_description_test_set.csv").patient_id
                           for t in ("mass", "calc")]))
    return o[~o.paciente.isin(teste)].set_index("caminho")


def metricas(y, p):
    pr = p >= 0.5
    return {"auc": roc_auc_score(y, p), "acc": float((pr == y).mean()),
            "sens": float(pr[y == 1].mean()), "espec": float(1 - pr[y == 0].mean())}


def boot_delta(y, pa, pb, grupos, n=2000, semente=0):
    """ΔAUC (b − a) com IC 95%, reamostrando PACIENTES (lesões do mesmo paciente andam juntas)."""
    rng = np.random.default_rng(semente)
    uni = np.unique(grupos)
    idx = {g: np.where(grupos == g)[0] for g in uni}
    ds = []
    for _ in range(n):
        i = np.concatenate([idx[g] for g in rng.choice(uni, len(uni))])
        if y[i].min() == y[i].max():
            continue
        ds.append(roc_auc_score(y[i], pb[i]) - roc_auc_score(y[i], pa[i]))
    ds = np.array(ds)
    return float(roc_auc_score(y, pb) - roc_auc_score(y, pa)), float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))


def cdd_previsoes(pesos):
    """P(maligno) do ensemble (média das redes, com TTA) nas 650 imagens com lesão do CDD-CESM."""
    import torch
    from PIL import Image
    sys.path.insert(0, str(H / "MARIA/MARIA/modelo"))
    sys.argv = ["x"]
    import maria as M
    cache = AQUI / "resultados" / "_cdd_recortes.npz"
    if cache.is_file():
        z = np.load(cache, allow_pickle=True)
        recs, y, grupos = list(z["recs"]), z["y"], z["grupos"]
    else:
        x = pd.read_excel(H / "MARIA/dados/cdd_cesm/Radiology-manual-annotations.xlsx", sheet_name="all")
        x = x[x.Type == "DM"].copy()
        x["chave"] = "CDD_" + x.Image_name.str.strip()
        x = x[x["Pathology Classification/ Follow up"].isin(["Benign", "Malignant"])]
        a = pd.read_csv(H / "MARIA/dados/preparados/deteccao/anotacoes_cdd.csv").dropna(subset=["x0"])
        a["area"] = (a.x1 - a.x0) * (a.y1 - a.y0)
        maior = a.sort_values("area").groupby("chave").tail(1).set_index("chave")
        arquivos = {p.stem: p for p in (H / "MARIA/dados/cdd_cesm").rglob("*_DM_*.jpg")}
        recs, y, grupos = [], [], []
        for r in x.itertuples():
            if r.chave not in maior.index:
                continue
            b = maior.loc[r.chave]
            img = np.asarray(Image.open(arquivos[r.chave[4:]]).convert("L")).astype(np.float32)
            f = b.largura_orig / b.largura
            Hh, W = img.shape
            x0, y0, x1, y1 = [int(v * f) for v in (b.x0, b.y0, b.x1, b.y1)]
            recs.append(img[max(0, y0 - 20):min(Hh, y1 + 20), max(0, x0 - 20):min(W, x1 + 20)].astype(np.uint8))
            y.append(int(x.loc[r.Index, "Pathology Classification/ Follow up"] == "Malignant"))
            grupos.append(int(r.Patient_ID))
        y, grupos = np.array(y), np.array(grupos)
        np.savez_compressed(cache, recs=np.array(recs, dtype=object), y=y, grupos=grupos)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modelos = [M.carregar(M.ClassificadorMammoCLIP(), p, dev) for p in pesos]
    with torch.no_grad():
        p = np.array([M.prob_maligno(modelos, r.astype(np.float32), dev)[0] for r in recs])
    return y, p, grupos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--novo", default="atributos")
    ap.add_argument("--controle", default="controle")
    ap.add_argument("--sem_cdd", action="store_true")
    args = ap.parse_args()
    o = {"em uso": ler_oof(EM_USO_OOF)}
    for nome in (args.controle, args.novo):
        arq = RES / nome / "oof.csv"
        if arq.is_file():
            o[nome] = ler_oof(arq)
    comum = sorted(set.intersection(*[set(v.index) for v in o.values()]))
    base = o["em uso"].loc[comum]
    y, grupos, dobra, achado = (base.y_patologia.to_numpy(), base.paciente.to_numpy(), base.dobra.to_numpy(),
                                base.y_achado.to_numpy())
    P = {k: v.loc[comum, "p_maligno"].to_numpy() for k, v in o.items()}
    rel = {"lesoes": len(comum), "pacientes": int(len(np.unique(grupos))), "oof": {}, "cdd": {}}

    print(f"\nCBIS-DDSM fora-da-dobra (sem pacientes do teste oficial): {len(comum)} lesões, "
          f"{len(np.unique(grupos))} pacientes\n" + "-" * 96)
    print(f"{'modelo':<14}{'AUC':>7}{'acc':>8}{'sens':>8}{'espec':>8}   AUC por dobra            massa  calcif.")
    for k, p in P.items():
        m = metricas(y, p)
        por_dobra = [roc_auc_score(y[dobra == d], p[dobra == d]) for d in sorted(np.unique(dobra))]
        tipo = [roc_auc_score(y[achado == t], p[achado == t]) for t in (0, 1)]
        rel["oof"][k] = {**m, "auc_por_dobra": por_dobra, "auc_massa": tipo[0], "auc_calcificacao": tipo[1]}
        print(f"{k:<14}{m['auc']:>7.3f}{m['acc']*100:>7.1f}%{m['sens']*100:>7.1f}%{m['espec']*100:>7.1f}%   "
              + " ".join(f"{a:.3f}" for a in por_dobra) + f"   {tipo[0]:.3f}  {tipo[1]:.3f}")
    comparacoes = [(args.controle, args.novo), ("em uso", args.novo), ("em uso", args.controle)]
    print("\nDiferenças (IC 95%, bootstrap por paciente; IC que inclui 0 = sem diferença demonstrada):")
    for a, b in comparacoes:
        if a in P and b in P:
            d = boot_delta(y, P[a], P[b], grupos)
            melhores = sum(rel["oof"][b]["auc_por_dobra"][i] > rel["oof"][a]["auc_por_dobra"][i] for i in range(5))
            rel["oof"][f"{b} − {a}"] = {"delta_auc": d[0], "ic95": d[1:], "dobras_melhores": melhores}
            print(f"   {b} − {a}: ΔAUC {d[0]:+.4f} [{d[1]:+.4f}; {d[2]:+.4f}] | melhor em {melhores}/5 dobras")

    if not args.sem_cdd:
        print("\nCDD-CESM (externo, ensemble de 5 redes com TTA):")
        pesos = {"em uso": EM_USO_PESOS}
        for nome in (args.controle, args.novo):
            arqs = [RES / nome / f"modelo_dobra_{k}_maria.pth" for k in range(1, 6)]
            if all(a.is_file() for a in arqs):
                pesos[nome] = arqs
        Pc = {}
        for k, ps in pesos.items():
            yc, Pc[k], gc = cdd_previsoes(ps)
            rel["cdd"][k] = metricas(yc, Pc[k])
            print(f"   {k:<14} AUC {rel['cdd'][k]['auc']:.3f}  acc {rel['cdd'][k]['acc']*100:.1f}%  "
                  f"sens {rel['cdd'][k]['sens']*100:.1f}%  espec {rel['cdd'][k]['espec']*100:.1f}%")
        for a, b in comparacoes:
            if a in Pc and b in Pc:
                d = boot_delta(yc, Pc[a], Pc[b], gc)
                rel["cdd"][f"{b} − {a}"] = {"delta_auc": d[0], "ic95": d[1:]}
                print(f"   {b} − {a}: ΔAUC {d[0]:+.4f} [{d[1]:+.4f}; {d[2]:+.4f}]")

    c = rel["oof"].get(f"{args.novo} − {args.controle}")
    e = rel["cdd"].get(f"{args.novo} − em uso")
    if c:
        ok_oof = c["ic95"][0] > 0 and c["dobras_melhores"] >= 4
        ok_cdd = e is None or e["delta_auc"] >= -0.005
        rel["decisao"] = {"oof_ok": ok_oof, "cdd_ok": ok_cdd, "adotar": bool(ok_oof and ok_cdd and e is not None)}
        print(f"\nDECISÃO: fora-da-dobra {'OK' if ok_oof else 'NÃO atende'} | CDD-CESM "
              f"{'OK' if ok_cdd else 'NÃO atende'}{' (não avaliado)' if e is None else ''} -> "
              + ("ADOTAR (substituir os pesos em uso, com manifesto novo)" if rel["decisao"]["adotar"]
                 else "manter o modelo em uso"))
    (RES / "relatorio_comparacao.json").write_text(json.dumps(rel, indent=1, ensure_ascii=False, default=float))
    print(f"\n💾 {RES / 'relatorio_comparacao.json'}")


if __name__ == "__main__":
    main()
