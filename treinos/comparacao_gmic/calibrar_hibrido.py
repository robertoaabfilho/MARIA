"""
Calibração do híbrido GMIC + MARIA (prioridade da MAMA), com as metades do CMMD separadas por paciente:
  metade A -> escolhe tudo (escala comum, escore 0-1 e limites de prioridade);
  metade B -> confere (nada é ajustado nela).

Escore da mama = média dos logits padronizados (z) da P do GMIC (média das imagens da mama) e da P do MARIA
(máxima das lesões da mama; recorte + contexto, P bruta). O escore 0-1 é uma regressão logística desse valor na
metade A com pesos equilibrados (o CMMD tem 70% de câncer; o escore NÃO é a probabilidade de câncer, serve para
ordenar e definir a prioridade). Limites: os que mantêm a SENSIBILIDADE da prioridade em uso no CMMD
(alta 79%, média 95%) -> o ganho aparece na especificidade.

Saída: entra em MARIA/modelo/calibracao.json -> "hibrido_gmic" (com --gravar) e resultados/calibracao_hibrido.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

AQUI = Path(__file__).resolve().parent
CAL = Path.home() / "MARIA/MARIA/modelo/calibracao.json"
EPS = 1e-3


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def main():
    entrada = next((sys.argv[i + 1] for i, x in enumerate(sys.argv) if x == "--entrada"), "resultados/gmic_por_mama.csv")
    d = pd.read_csv(AQUI / entrada)
    print("entrada:", entrada)
    cal = json.loads(CAL.read_text(encoding="utf-8"))
    pc = cal["patologia_contexto"]
    d["maria_cal"] = 1 / (1 + np.exp(-(pc["a"] * logit(d.maria) + pc["b"])))
    pac = np.sort(d.ID1.unique())
    rng = np.random.default_rng(42)
    A = set(rng.choice(pac, len(pac) // 2, replace=False))
    a, b = d[d.ID1.isin(A)].copy(), d[~d.ID1.isin(A)].copy()

    # metas de sensibilidade = as da prioridade em uso (recorte + contexto), medidas na metade A
    pri = cal["prioridade_contexto"]
    meta = {k: float((a.maria_cal[a.y == 1] >= pri[k]).mean()) for k in ("alta", "media")}

    gm, gs = float(logit(a.gmic_media).mean()), float(logit(a.gmic_media).std())
    mm, ms = float(logit(a.maria).mean()), float(logit(a.maria).std())
    sem_lesao = float(np.quantile(a.maria, 0.01))          # mama sem lesão detectada: P do MARIA = 1º percentil

    def bruto(df):
        return ((logit(df.gmic_media) - gm) / gs + (logit(df.maria) - mm) / ms) / 2

    lr = LogisticRegression(class_weight="balanced").fit(np.asarray(bruto(a))[:, None], a.y)
    coef, inter = float(lr.coef_[0, 0]), float(lr.intercept_[0])

    def escore(df):
        return 1 / (1 + np.exp(-(coef * bruto(df) + inter)))

    a["escore"], b["escore"] = escore(a), escore(b)
    limites = {k: float(np.quantile(a.escore[a.y == 1], 1 - meta[k])) for k in ("alta", "media")}

    def ponto(df, col, lim):
        y, s = df.y.to_numpy(), df[col].to_numpy()
        return {"sens": round(float((s[y == 1] >= lim).mean()), 3), "esp": round(float((s[y == 0] < lim).mean()), 3)}

    rel = {"metade_A": {"mamas": len(a), "malignas": int(a.y.sum())},
           "metade_B": {"mamas": len(b), "malignas": int(b.y.sum())},
           "auc_B": {"MARIA (em uso)": round(roc_auc_score(b.y, b.maria), 3),
                     "GMIC": round(roc_auc_score(b.y, b.gmic_media), 3),
                     "híbrido": round(roc_auc_score(b.y, b.escore), 3)},
           "alta_B": {"MARIA (em uso)": ponto(b, "maria_cal", pri["alta"]), "híbrido": ponto(b, "escore", limites["alta"])},
           "media_B": {"MARIA (em uso)": ponto(b, "maria_cal", pri["media"]),
                       "híbrido": ponto(b, "escore", limites["media"])},
           "por_achado_B": {ach: {"MARIA": round(roc_auc_score(g.y, g.maria), 3),
                                  "GMIC": round(roc_auc_score(g.y, g.gmic_media), 3),
                                  "híbrido": round(roc_auc_score(g.y, g.escore), 3)}
                            for ach, g in b.groupby("abnormality")}}
    cfg = {"gmic_media": gm, "gmic_desvio": gs, "maria_media": mm, "maria_desvio": ms, "eps": EPS,
           "maria_sem_lesao": sem_lesao, "a": coef, "b": inter,
           "alta": round(limites["alta"], 4), "media": round(limites["media"], 4),
           "origem": f"CMMD (metade A: {len(a)} mamas, separada por paciente); conferido na metade B ({len(b)} mamas)",
           "nota": ("escore da mama = logística (pesos equilibrados) da média dos logits padronizados de GMIC (média das "
                    "imagens) e MARIA (máxima das lesões, recorte + contexto, P bruta); NÃO é a probabilidade de câncer. "
                    f"Limites com a sensibilidade da prioridade em uso: alta {meta['alta']:.0%}, média {meta['media']:.0%}."),
           "conferencia_metade_B": rel}
    print(json.dumps(rel, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in cfg.items() if k != "conferencia_metade_B"}, indent=1, ensure_ascii=False))
    cfg["entrada_gmic"] = entrada
    (AQUI / entrada).parent.joinpath("calibracao_hibrido.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False), encoding="utf-8")
    if "--gravar" in sys.argv:
        cal["hibrido_gmic"] = cfg
        CAL.write_text(json.dumps(cal, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"gravado em {CAL}")


if __name__ == "__main__":
    main()
