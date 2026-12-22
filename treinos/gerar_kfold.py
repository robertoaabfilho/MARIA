"""Métricas da validação cruzada (k-fold) da patologia por dobra -> modelo/desempenho.json["patologia"]["kfold"].
Fonte: previsões fora-da-dobra (OOF), sem os pacientes do teste oficial do CBIS-DDSM (mesmo filtro da calibração)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

BASE = Path.home() / "MARIA"
oof = pd.read_csv(BASE / "treinos/modelo_patologia/resultados/atributos_cdd/oof.csv")   # recorte em uso desde 20/11/2026
teste = set(pd.concat([pd.read_csv(Path.home() / f"CBIS_DDSM/{t}_case_description_test_set.csv").patient_id
                       for t in ("mass", "calc")]))
oof = oof[~oof.paciente.isin(teste)]
linhas = []
for k, g in oof.groupby("dobra"):
    y, p = g.y_patologia.to_numpy(), g.p_maligno.to_numpy()
    pr = (p >= 0.5).astype(int)
    linhas.append({"dobra": int(k), "lesoes": int(len(g)), "pacientes": int(g.paciente.nunique()),
                   "malignas": int(y.sum()), "auc": round(float(roc_auc_score(y, p)), 4),
                   "acuracia": round(float((pr == y).mean()), 4),
                   "sensibilidade": round(float(pr[y == 1].mean()), 4),
                   "especificidade": round(float(1 - pr[y == 0].mean()), 4)})
aucs = np.array([l["auc"] for l in linhas])
res = {"dobras": linhas, "auc_media": round(float(aucs.mean()), 4), "auc_desvio": round(float(aucs.std(ddof=1)), 4),
       "auc_conjunta": round(float(roc_auc_score(oof.y_patologia, oof.p_maligno)), 4),
       "fonte": "previsões fora-da-dobra (OOF) por paciente, sem o teste oficial do CBIS-DDSM"}
arq = BASE / "MARIA/modelo/desempenho.json"
d = json.loads(arq.read_text(encoding="utf-8"))
d["patologia"]["kfold"] = res
arq.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
print(pd.DataFrame(linhas).to_string(index=False))
print({k: v for k, v in res.items() if k != "dobras"})
