"""
Avalia e COMPARA detectores de lesão no mesmo teste (pacientes nunca vistos no treino):
  - CBIS-DDSM teste (filme digitalizado, só imagens com lesão)
  - CDD-CESM teste (mamografia digital): imagens com lesão + exames NORMAIS
Relata: sensibilidade por lesão (FROC), falsos positivos em exame NORMAL, e tudo por DENSIDADE mamária.
Ponto de operação de cada detector = o "limiar" do seu .json (1 FP/imagem na validação dele).

Uso:  python3 avaliar_deteccao.py --nomes detector_lesao detector_lesao_cdd
Saída: tabela no console + avaliacao_deteccao.json
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from treinar_deteccao import AQUI, DadosDeteccao, acerto, criar_detector, froc, prever

ACR = {"A": 1, "B": 2, "C": 3, "D": 4}


def densidades(raiz_cbis, xlsx_cdd):
    d = {}
    for f in ("mass_case_description_train_set", "calc_case_description_train_set",
              "mass_case_description_test_set", "calc_case_description_test_set"):
        x = pd.read_csv(Path(raiz_cbis) / f"{f}.csv")
        x.columns = [c.strip().replace(" ", "_") for c in x.columns]
        for r in x.itertuples():
            if 1 <= int(r.breast_density) <= 4:
                d[f"{r.patient_id}_{r.left_or_right_breast}_{r.image_view}"] = int(r.breast_density)
    c = pd.read_excel(xlsx_cdd, sheet_name="all")
    c = c[c.Type == "DM"]
    for nome, v in zip(c["Image_name"], c["Breast density (ACR)"]):
        if str(v).strip() in ACR:
            d[f"CDD_{str(nome).strip()}"] = ACR[str(v).strip()]
    return d


def fp_e_acertos(prev, dados, limiar):
    """Por imagem: nº de falsos positivos e, por lesão, se foi encontrada (com score >= limiar)."""
    fps, achadas = {}, {}
    for k in dados.chaves:
        cx, sc = prev[k]
        cx = cx[sc >= limiar]
        gt = torch.from_numpy(dados.caixas[k]).reshape(-1, 4)
        a = acerto(cx, gt)
        fps[k] = int((~a.any(1)).sum()) if len(cx) else 0
        achadas[k] = a.any(0).tolist() if len(gt) else []
    return fps, achadas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nomes", nargs="+", default=["detector_lesao"])
    ap.add_argument("--dados", default=os.path.expanduser("~/MARIA/dados/preparados/deteccao"))
    ap.add_argument("--cbis", default=os.path.expanduser("~/CBIS_DDSM"))
    ap.add_argument("--cdd_xlsx", default=os.path.expanduser(
        "~/MARIA/dados/cdd_cesm/Radiology-manual-annotations.xlsx"))
    args = ap.parse_args()
    pasta = Path(args.dados)
    dens = densidades(args.cbis, args.cdd_xlsx)

    cbis = pd.read_csv(pasta / "anotacoes.csv")
    cdd = pd.read_csv(pasta / "anotacoes_cdd.csv")
    conjuntos = {
        "CBIS teste (com lesão)": cbis[cbis.divisao == "teste"],
        "CDD teste (com lesão)": cdd[(cdd.divisao == "teste") & (cdd.patologia != "NORMAL")],
        "CDD teste NORMAIS": cdd[(cdd.divisao == "teste") & (cdd.patologia == "NORMAL")],
    }
    dados = {n: DadosDeteccao(d, pasta / "imagens", False) for n, d in conjuntos.items()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    saida = {}
    for nome in args.nomes:
        cfg = json.loads((AQUI / f"{nome}.json").read_text())
        limiar = cfg["limiar"]
        modelo = criar_detector(pretreino=False).to(device)
        modelo.load_state_dict(torch.load(AQUI / f"{nome}.pth", map_location=device))
        print(f"\n{'=' * 100}\n{nome}  (ponto de operação: score >= {limiar:.3f})\n{'=' * 100}")
        res = {"limiar": limiar}
        linhas_dens = []
        for cj, d in dados.items():
            prev = prever(modelo, d, device)
            fps, achadas = fp_e_acertos(prev, d, limiar)
            n_img = len(d.chaves)
            fp_img = np.mean(list(fps.values()))
            if "NORMAIS" in cj:
                com_caixa = np.mean([v > 0 for v in fps.values()])
                print(f"{cj:<26} {n_img} imagens: {fp_img:.2f} falsos positivos/imagem | "
                      f"{com_caixa * 100:.0f}% dos exames normais com pelo menos 1 caixa")
                res[cj] = {"n": n_img, "fp_por_imagem": fp_img, "frac_normais_com_caixa": com_caixa}
            else:
                curva, n_les = froc(prev, d)
                sens = np.mean([x for v in achadas.values() for x in v])
                print(f"{cj:<26} {n_img} imagens, {n_les} lesões: no ponto de operação sensibilidade "
                      f"{sens * 100:.1f}% com {fp_img:.2f} FP/imagem")
                print(f"{'':<26} FROC: " + "  ".join(f"{k}FP {v[0] * 100:.1f}%" for k, v in curva.items()))
                res[cj] = {"n_imagens": n_img, "n_lesoes": n_les, "sensibilidade": sens, "fp_por_imagem": fp_img,
                           "froc": {str(k): v[0] for k, v in curva.items()}}
            for k in d.chaves:
                linhas_dens.append({"conjunto": cj, "densidade": dens.get(k), "fp": fps[k],
                                    "lesoes": len(achadas[k]), "achadas": sum(achadas[k])})
        t = pd.DataFrame(linhas_dens).dropna(subset=["densidade"])
        t["densidade"] = t.densidade.astype(int)
        t["grupo"] = np.where(t.densidade >= 3, "densa (3-4)", "não densa (1-2)")
        print("\nPor densidade (todas as imagens com lesão do CBIS + CDD; normais só do CDD):")
        res["por_densidade"] = {}
        for col in ("densidade", "grupo"):
            for g, x in t.groupby(col):
                les = x[~x.conjunto.str.contains("NORMAIS")]
                nor = x[x.conjunto.str.contains("NORMAIS")]
                sens = les.achadas.sum() / max(1, les.lesoes.sum())
                txt = (f"   {str(g):<16} sensibilidade {sens * 100:5.1f}% ({les.lesoes.sum()} lesões) | "
                       f"FP/imagem com lesão {les.fp.mean():.2f}")
                if len(nor):
                    txt += f" | normais: {nor.fp.mean():.2f} FP/imagem, {(nor.fp > 0).mean() * 100:.0f}% com caixa (n={len(nor)})"
                print(txt)
                res["por_densidade"][str(g)] = {"sensibilidade": sens, "n_lesoes": int(les.lesoes.sum()),
                                                "fp_img_lesao": float(les.fp.mean()),
                                                "fp_img_normal": float(nor.fp.mean()) if len(nor) else None,
                                                "n_normais": int(len(nor))}
        saida[nome] = res
    json.dump(saida, open(AQUI / "avaliacao_deteccao.json", "w"), indent=2, ensure_ascii=False, default=float)


if __name__ == "__main__":
    main()
