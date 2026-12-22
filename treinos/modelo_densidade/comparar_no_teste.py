"""Densidade, TESTE reservado (1.050 imagens): modelo em uso (ResNet-50 768 px) × candidato (mesmo protocolo).
Calcula as previsões do modelo em uso com os pesos de MARIA/modelo/modelo_densidade e compara pareado por paciente."""
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import cohen_kappa_score

AQUI = Path(__file__).resolve().parent
from treinar_densidade import Dados, criar_modelo, prever, rotulos  # noqa: E402


def main():
    cand = np.load(AQUI / (sys.argv[1] if len(sys.argv) > 1 else "dens768_mammoclip_teste.npz"), allow_pickle=True)
    rot = rotulos(str(Path.home() / "CBIS_DDSM"), str(Path.home() / "MARIA/dados/cdd_cesm/Radiology-manual-annotations.xlsx"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = criar_modelo(pretreino=False).to(dev)
    m.load_state_dict(torch.load(Path.home() / "MARIA/MARIA/modelo/modelo_densidade/densidade.pth", map_location=dev))
    p_uso = prever(m, Dados(list(cand["chave"]), rot, Path.home() / "MARIA/dados/preparados/deteccao/imagens", False, 768), dev)
    y, fonte, pac = cand["y"], cand["fonte"], cand["paciente"]
    pred = {"em uso (ResNet-50)": p_uso.argmax(1), "candidato": cand["p"].argmax(1)}


    def med(y, p, k):
        if k == "kappa":
            return cohen_kappa_score(y, p, weights="linear")
        if k == "densa_x_nao":
            return ((p >= 2) == (y >= 2)).mean()
        return (p[y == 3] == 3).mean() if (y == 3).any() else np.nan


    print(f"{'modelo':<22}{'conjunto':<9}{'kappa':>7}{'densa×não':>11}{'sens D':>8}  (n, nº de D)")
    for nome, p in pred.items():
        for c, mk in (("todas", np.ones(len(y), bool)), ("filme", fonte == "cbis"), ("digital", fonte == "cdd_cesm")):
            print(f"{nome:<22}{c:<9}{med(y[mk], p[mk], 'kappa'):>7.3f}{med(y[mk], p[mk], 'densa_x_nao')*100:>10.1f}%"
                  f"{med(y[mk], p[mk], 'sens'):>7.0%}  ({mk.sum()}, {int((y[mk] == 3).sum())})")
    rng = np.random.default_rng(0)
    print("\ncandidato − em uso (IC 95%, bootstrap por paciente):")
    for c, mk in (("todas", np.ones(len(y), bool)), ("digital", fonte == "cdd_cesm")):
        yy, a, b, g = y[mk], pred["em uso (ResNet-50)"][mk], pred["candidato"][mk], pac[mk]
        uni = np.unique(g); idx = {k: np.where(g == k)[0] for k in uni}
        for k in ("kappa", "densa_x_nao", "sens"):
            ds = []
            for _ in range(2000):
                i = np.concatenate([idx[u] for u in rng.choice(uni, len(uni))])
                v = med(yy[i], b[i], k) - med(yy[i], a[i], k)
                if not np.isnan(v):
                    ds.append(v)
            print(f"   {c:<8}{k:<12} Δ {med(yy, b, k) - med(yy, a, k):+.3f} [{np.percentile(ds, 2.5):+.3f}; {np.percentile(ds, 97.5):+.3f}]")


if __name__ == "__main__":
    main()
