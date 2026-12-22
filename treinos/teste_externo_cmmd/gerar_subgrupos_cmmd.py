"""
Validação externa da patologia no CMMD (TCIA, CC BY 4.0) com o modelo EM USO (recorte + contexto, calibração e
limite de prioridade do calibracao.json) -> desempenho.json["subgrupos_externos"] (página "Sobre o modelo").
Usa as previsões já calculadas por avaliar_cmmd.py (caixas_previsoes.csv: colunas p_item2_cdd e p_contexto, que são
exatamente os pesos instalados em MARIA/modelo/modelo_patologia). Unidade: mama (maior P entre as caixas do detector).
Também guarda a comparação dos modelos testados (desempenho.json["validacao_cmmd"]).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

AQUI = Path(__file__).resolve().parent
PROJETO = Path.home() / "MARIA/MARIA"


def main():
    cal = json.loads((PROJETO / "modelo/calibracao.json").read_text(encoding="utf-8"))
    pc_cfg, alta = cal["patologia_contexto"], cal.get("prioridade_contexto", cal["prioridade"])["alta"]
    cx = pd.read_csv(AQUI / "resultados/caixas_previsoes.csv")
    d = pd.read_csv(AQUI / "resultados/previsoes_por_mama.csv")
    cx["p"] = cx[["p_item2_cdd", "p_contexto"]].mean(axis=1)
    d["p"] = d.mama.map(cx.groupby("mama")["p"].max()).fillna(0.0)
    lg = np.log(np.clip(d.p, 1e-4, 1 - 1e-4) / (1 - np.clip(d.p, 1e-4, 1 - 1e-4)))
    d["p_cal"] = np.where(d.p > 0, 1 / (1 + np.exp(-(pc_cfg["a"] * lg + pc_cfg["b"]))), 0.0)
    nomes_achado = {"mass": "massa", "calcification": "calcificação", "both": "massa + calcificação"}
    d["Tipo de achado"] = d.abnormality.map(nomes_achado)
    d["Faixa etária"] = pd.cut(d.Age, [0, 39, 49, 59, 69, 200], labels=["< 40", "40–49", "50–59", "60–69", "≥ 70"]).astype(str)

    def met(g):
        if g.y.nunique() < 2 or len(g) < 15:
            return None
        alt_ = g.p_cal >= alta
        return {"n": int(len(g)), "malignos": int(g.y.sum()), "auc": float(roc_auc_score(g.y, g.p)),
                "sens": float(alt_[g.y == 1].mean()), "espec": float(1 - alt_[g.y == 0].mean()),
                "p_cal_media_malignos": float(g.p_cal[g.y == 1].mean()), "p_cal_media_benignos": float(g.p_cal[g.y == 0].mean())}

    saida = {"nome": "CMMD", "base": "CMMD (TCIA, CC BY 4.0): mamografia digital da China, 1.775 pacientes, rótulo por "
                                     "mama confirmado por biópsia; nenhuma imagem usada no treino",
             "unidade": "mama", "limiar_alta": alta,
             "descricao": "Caminho completo do MARIA sem marcação do médico: detector -> patologia (recorte + contexto) "
                          "em cada caixa -> a mama recebe a maior probabilidade. Sensibilidade e especificidade da "
                          f"PRIORIDADE ALTA (P calibrada >= {alta:.2f}).".replace(".", ",", 1),
             "geral": met(d), "subgrupos": {}}
    for col in ("Faixa etária", "Tipo de achado"):
        saida["subgrupos"][col] = {str(k): v for k, g in d.groupby(col) if (v := met(g))}
    faixas = np.clip((d.p_cal * 10).astype(int), 0, 9)
    saida["calibracao"] = [{"p_media": float(d.p_cal[faixas == k].mean()), "maligno_observado": float(d.y[faixas == k].mean()),
                            "n": int((faixas == k).sum())} for k in range(10) if (faixas == k).sum() >= 10]
    rel = json.loads((AQUI / "resultados/relatorio.json").read_text(encoding="utf-8"))
    comp = {nome: {"auc": r["auc"], "ic95": r["ic95"]} for nome, r in rel["modelos"].items()}
    arq = PROJETO / "modelo/desempenho.json"
    D = json.loads(arq.read_text(encoding="utf-8"))
    D["subgrupos_externos"] = saida
    D["validacao_cmmd"] = {"mamas": rel["mamas"], "malignas": rel["malignas"], "deteccao": rel["deteccao"],
                           "modelos": comp,
                           "nota": "P por mama com inferência em fp16 e TTA na GPU (difere até ~0,01 do maria.py); "
                                   "a comparação entre modelos é justa (todos iguais)"}
    arq.write_text(json.dumps(D, ensure_ascii=False, indent=1), encoding="utf-8")
    g = saida["geral"]
    print(f"CMMD (modelo em uso): {g['n']} mamas, AUC {g['auc']:.3f}, prioridade alta: sens {g['sens']:.0%} espec {g['espec']:.0%}")
    for k, v in saida["subgrupos"].items():
        print(f"  {k}: " + ", ".join(f"{kk} {vv['auc']:.3f}" for kk, vv in v.items()))


if __name__ == "__main__":
    main()
