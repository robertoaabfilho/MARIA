"""
Gera MARIA/modelo/calibracao.json: calibração da P(maligno) (Platt: logística sobre o logit), limites de prioridade
e de incerteza. Duas calibrações (a patologia tem duas saídas):
  patologia           só o RECORTE (recortes fornecidos)      -> OOF do item 2 (atributos_cdd) no CBIS-DDSM
  patologia_contexto  RECORTE + CONTEXTO (caixas da completa) -> média dos OOF do item 2 e do contexto no CBIS-DDSM
Os OOF são fora-da-dobra, sem os pacientes do teste oficial. O ganho é medido em validação cruzada por dobra.
Depois, o calibrar_cmmd.py (teste_externo_cmmd/) compara a calibração do recorte + contexto daqui com uma ajustada
em mamografia digital (CMMD) e substitui a daqui se for melhor na metade de teste.
LIMITAÇÃO: a população do CBIS-DDSM é de lesões já suspeitas (≈42% malignas), não de rastreamento.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

BASE = Path.home() / "MARIA"
OOF_RECORTE = BASE / "treinos/modelo_patologia/resultados/atributos_cdd/oof.csv"   # em uso desde 20/11/2026
OOF_CONTEXTO = BASE / "treinos/experimentos_patologia/kfold_mc_contexto_512_final/oof.csv"


def ece(prob, y, n=10):
    b = np.clip((prob * n).astype(int), 0, n - 1)
    return float(sum(abs(prob[b == k].mean() - y[b == k].mean()) * (b == k).mean() for k in range(n) if (b == k).any()))


def ajustar(p, y, dobra, origem):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    lg = np.log(p / (1 - p)).reshape(-1, 1)
    cal_cv = np.zeros_like(p)
    for d in np.unique(dobra):
        lr = LogisticRegression(C=1e6).fit(lg[dobra != d], y[dobra != d])
        cal_cv[dobra == d] = lr.predict_proba(lg[dobra == d])[:, 1]
    lr = LogisticRegression(C=1e6).fit(lg, y)
    res = {"antes": {"brier": float(np.mean((p - y) ** 2)), "ece": ece(p, y)},
           "depois_validacao_cruzada": {"brier": float(np.mean((cal_cv - y) ** 2)), "ece": ece(cal_cv, y)}}
    print(f"{origem}: a={lr.coef_[0, 0]:.3f} b={lr.intercept_[0]:.3f} | ECE {res['antes']['ece']:.3f} -> "
          f"{res['depois_validacao_cruzada']['ece']:.3f} (validação cruzada)")
    return {"metodo": "platt", "a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0]), "n": int(len(y)),
            "origem": origem, "avaliacao": res}


def main():
    teste = set(pd.concat([pd.read_csv(Path.home() / f"CBIS_DDSM/{t}_case_description_test_set.csv").patient_id
                           for t in ("mass", "calc")]))
    r = pd.read_csv(OOF_RECORTE)
    c = pd.read_csv(OOF_CONTEXTO).set_index("caminho")
    r = r[~r.paciente.isin(teste)].copy()
    r["p_ctx"] = c.loc[r.caminho, "p_maligno"].to_numpy()
    y, dobra = r.y_patologia.to_numpy(), r.dobra.to_numpy()
    cfg = {
        "patologia": ajustar(r.p_maligno.to_numpy(), y, dobra,
                             "OOF do CBIS-DDSM, só recorte (lesões já suspeitas, ~42% malignas)"),
        "patologia_contexto": ajustar(((r.p_maligno + r.p_ctx) / 2).to_numpy(), y, dobra,
                                      "OOF do CBIS-DDSM, média recorte + contexto (lesões já suspeitas)"),
        "prioridade": {"alta": 0.50, "media": 0.20,
                       "nota": "só recorte, sobre a P(maligno) CALIBRADA: alta >= 0,50; média >= 0,20; baixa < 0,20"},
        # Recorte + contexto: limite da prioridade ALTA escolhido no CMMD (mamografia digital) para ~80% de
        # sensibilidade (metade A dos pacientes) e conferido na metade B: 77% sens / 53% espec, contra 79% / 47% do
        # modelo anterior (só recorte, limite 0,50). Sensibilidade e especificidade não dependem da proporção de câncer
        # da base; a probabilidade calibrada (que depende) continua a do CBIS. Ver teste_externo_cmmd/calibrar_cmmd.py.
        "prioridade_contexto": {"alta": 0.37, "media": 0.20,
                                "nota": "recorte + contexto: alta >= 0,37 (≈80% de sensibilidade em mamografia digital, "
                                        "CMMD); média >= 0,20"},
        "incerteza": {"desvio_maximo": 0.15, "faixa_incerta": [0.35, 0.65],
                      "nota": "desvio-padrão entre as redes acima do máximo, ou P calibrada na faixa incerta = resultado incerto"},
    }
    (BASE / "MARIA/modelo/calibracao.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    print("✅ calibracao.json gravado")


if __name__ == "__main__":
    main()
