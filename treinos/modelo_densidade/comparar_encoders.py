"""
Densidade: compara codificadores (mesmas 5 dobras por paciente, mesmas imagens, 512 px) pelas previsões OOF.
  enc_resnet50       ResNet-50 ImageNet (= arquitetura em uso; controle)
  enc_mammoclip_b2   EfficientNet-B2 do Mammo-CLIP (pré-treinada em MAMOGRAFIAS)
  enc_convnext_tiny  ConvNeXt-Tiny ImageNet
Bootstrap pareado por PACIENTE. Critério (definido antes): o novo codificador é adotado se o kappa no
DIGITAL (CDD-CESM) melhora com IC 95% acima de 0 e o kappa geral não cai mais de 0,01. A sensibilidade da
densidade 4 no digital é mostrada, mas tem poucos casos (IC largo) e não decide sozinha.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

AQUI = Path(__file__).resolve().parent
NOMES = ["enc_resnet50", "enc_mammoclip_b2", "enc_convnext_tiny"]


def med(y, pred):
    return {"kappa": cohen_kappa_score(y, pred, weights="linear") if len(set(y)) > 1 else np.nan,
            "densa_x_nao": float(((pred >= 2) == (y >= 2)).mean()),
            "sens_d4": float((pred[y == 3] == 3).mean()) if (y == 3).any() else np.nan, "n": len(y),
            "n_d4": int((y == 3).sum())}


def boot(y, pa, pb, grupos, chave, n=1000):
    rng = np.random.default_rng(0)
    uni = np.unique(grupos)
    idx = {g: np.where(grupos == g)[0] for g in uni}
    ds = []
    for _ in range(n):
        i = np.concatenate([idx[g] for g in rng.choice(uni, len(uni))])
        a, b = med(y[i], pa[i])[chave], med(y[i], pb[i])[chave]
        if not (np.isnan(a) or np.isnan(b)):
            ds.append(b - a)
    return float(np.mean(ds)), float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))


def main():
    oof = {n: np.load(AQUI / f"{n}_oof.npz", allow_pickle=True) for n in NOMES if (AQUI / f"{n}_oof.npz").is_file()}
    if "enc_resnet50" not in oof:
        sys.exit("falta o controle enc_resnet50_oof.npz")
    ref = oof["enc_resnet50"]
    y, fonte, pac = ref["y"], ref["fonte"], ref["paciente"]
    for n, z in oof.items():
        assert (z["chave"] == ref["chave"]).all(), f"{n}: imagens/ordem diferentes do controle"
    pred = {n: z["p"].argmax(1) for n, z in oof.items()}
    rel = {}
    print(f"{'codificador':<20}{'conjunto':<10}{'kappa':>7}{'densa×não':>11}{'sens D':>8}  (n, nº de D)")
    for n, p in pred.items():
        rel[n] = {}
        for nome, m in (("todas", np.ones(len(y), bool)), ("filme", fonte == "cbis"), ("digital", fonte == "cdd_cesm")):
            r = med(y[m], p[m])
            rel[n][nome] = r
            print(f"{n:<20}{nome:<10}{r['kappa']:>7.3f}{r['densa_x_nao']*100:>10.1f}%{r['sens_d4']*100:>7.0f}%  ({r['n']}, {r['n_d4']})")
    print("\nDiferença contra o controle (IC 95%, bootstrap por paciente):")
    for n in pred:
        if n == "enc_resnet50":
            continue
        rel[n]["delta"] = {}
        for nome, m in (("todas", np.ones(len(y), bool)), ("digital", fonte == "cdd_cesm")):
            for chave in ("kappa", "sens_d4"):
                d = boot(y[m], pred["enc_resnet50"][m], pred[n][m], pac[m], chave)
                rel[n]["delta"][f"{chave}_{nome}"] = d
                print(f"   {n:<20} {chave:<8} {nome:<8} Δ {d[0]:+.3f} [{d[1]:+.3f}; {d[2]:+.3f}]")
        dk_dig, dk_tot = rel[n]["delta"]["kappa_digital"], rel[n]["delta"]["kappa_todas"]
        rel[n]["adotar"] = bool(dk_dig[1] > 0 and dk_tot[0] >= -0.01)
        print(f"   -> {n}: {'ATENDE o critério' if rel[n]['adotar'] else 'não atende o critério'}")
    (AQUI / "comparacao_encoders.json").write_text(json.dumps(rel, indent=1, default=float))


if __name__ == "__main__":
    main()
