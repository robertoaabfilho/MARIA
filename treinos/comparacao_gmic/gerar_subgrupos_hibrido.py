"""
Validação externa no CMMD do MARIA EM USO com o GMIC (prioridade da mama = híbrido GMIC + MARIA) ->
desempenho.json["subgrupos_externos"] (página "Sobre o modelo"), com o MARIA sozinho ao lado para comparação.

Só a METADE B dos pacientes (a escala e os limites do híbrido foram escolhidos na metade A; mesma divisão de
calibrar_hibrido.py, semente 42). Unidade: mama biopsiada (rótulo do CMMD). A curva de calibração continua sendo a
da P(maligno) da LESÃO (é ela que aparece como probabilidade; o escore da mama não é probabilidade).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

AQUI = Path(__file__).resolve().parent
PROJETO = Path.home() / "MARIA/MARIA"
sys.path.insert(0, str(PROJETO / "modelo"))
import maria  # noqa: E402


def main():
    cal = json.loads((PROJETO / "modelo/calibracao.json").read_text(encoding="utf-8"))
    cfg, pc, alta_m = cal["hibrido_gmic"], cal["patologia_contexto"], cal["prioridade_contexto"]["alta"]
    d = pd.read_csv(AQUI / "resultados/gmic_por_mama.csv")          # mamas biopsiadas: y, gmic_media, maria, Age...
    pac = np.sort(d.ID1.unique())
    A = set(np.random.default_rng(42).choice(pac, len(pac) // 2, replace=False))
    d = d[~d.ID1.isin(A)].copy()
    d["escore"] = [maria.escore_mama(g, m, cfg) for g, m in zip(d.gmic_media, d.maria)]
    lg = np.log(np.clip(d.maria, 1e-4, 1 - 1e-4) / (1 - np.clip(d.maria, 1e-4, 1 - 1e-4)))
    d["p_cal"] = 1 / (1 + np.exp(-(pc["a"] * lg + pc["b"])))
    d["Tipo de achado"] = d.abnormality.map({"mass": "massa", "calcification": "calcificação",
                                             "both": "massa + calcificação"})
    d["Faixa etária"] = pd.cut(d.Age, [0, 39, 49, 59, 69, 200],
                               labels=["< 40", "40–49", "50–59", "60–69", "≥ 70"]).astype(str)

    def met(g):
        if g.y.nunique() < 2 or len(g) < 15:
            return None
        al, al_m = g.escore >= cfg["alta"], g.p_cal >= alta_m
        return {"n": int(len(g)), "malignos": int(g.y.sum()), "auc": float(roc_auc_score(g.y, g.escore)),
                "sens": float(al[g.y == 1].mean()), "espec": float(1 - al[g.y == 0].mean()),
                "auc_maria": float(roc_auc_score(g.y, g.maria)), "sens_maria": float(al_m[g.y == 1].mean()),
                "espec_maria": float(1 - al_m[g.y == 0].mean())}

    saida = {"nome": "CMMD", "base": "CMMD (TCIA, CC BY 4.0): mamografia digital da China, rótulo por mama confirmado "
                                     "por biópsia; nenhuma imagem usada no treino",
             "unidade": "mama", "limiar_alta": cfg["alta"],
             "rotulo_limiar": "prioridade alta da mama, híbrido GMIC + MARIA",
             "descricao": "MARIA em uso, sem marcação do médico: detector -> patologia (recorte + contexto) em cada caixa; "
                          "a mama recebe a maior P, combinada com o GMIC (mamografia inteira) no escore da mama. Metade "
                          "B dos pacientes, que não entrou em nenhuma escolha. Entre parênteses nas tabelas: o MARIA "
                          "sozinho (sem o GMIC).",
             "geral": met(d), "subgrupos": {}}
    for col in ("Faixa etária", "Tipo de achado"):
        saida["subgrupos"][col] = {str(k): v for k, g in d.groupby(col) if (v := met(g))}
    faixas = np.clip((d.p_cal * 10).astype(int), 0, 9)
    saida["calibracao"] = [{"p_media": float(d.p_cal[faixas == k].mean()), "maligno_observado": float(d.y[faixas == k].mean()),
                            "n": int((faixas == k).sum())} for k in range(10) if (faixas == k).sum() >= 10]
    arq = PROJETO / "modelo/desempenho.json"
    D = json.loads(arq.read_text(encoding="utf-8"))
    D["subgrupos_externos"] = saida
    arq.write_text(json.dumps(D, ensure_ascii=False, indent=1), encoding="utf-8")
    g = saida["geral"]
    print(f"CMMD metade B: {g['n']} mamas | híbrido AUC {g['auc']:.3f} sens {g['sens']:.1%} esp {g['espec']:.1%} | "
          f"MARIA sozinho AUC {g['auc_maria']:.3f} sens {g['sens_maria']:.1%} esp {g['espec_maria']:.1%}")
    for k, v in saida["subgrupos"].items():
        print(f"  {k}: " + ", ".join(f"{kk} {vv['auc']:.3f} ({vv['auc_maria']:.3f})" for kk, vv in v.items()))


if __name__ == "__main__":
    main()
