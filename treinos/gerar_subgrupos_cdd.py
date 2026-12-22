"""
Validação externa da PATOLOGIA no CDD-CESM (mamografia digital, outro país, 2 equipamentos) com o modelo EM USO,
por subgrupo: idade, equipamento, densidade e tipo de achado. Acrescenta "subgrupos_externos" ao desempenho.json.
Unidade: imagem com lesão (recorte da maior região contornada + 20 px, como no detector), rótulo da imagem.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
from sklearn.metrics import roc_auc_score
BASE = Path.home() / "MARIA"
sys.path.insert(0, str(BASE / "MARIA/modelo")); sys.argv = ["x"]
import maria as M

x = pd.read_excel(BASE / "dados/cdd_cesm/Radiology-manual-annotations.xlsx", sheet_name="all")
x = x[x.Type == "DM"].copy(); x["chave"] = "CDD_" + x.Image_name.str.strip()
x = x[x["Pathology Classification/ Follow up"].isin(["Benign", "Malignant"])]
a = pd.read_csv(BASE / "dados/preparados/deteccao/anotacoes_cdd.csv").dropna(subset=["x0"])
a["area"] = (a.x1 - a.x0) * (a.y1 - a.y0)
maior = a.sort_values("area").groupby("chave").tail(1).set_index("chave")
arquivos = {p.stem: p for p in (BASE / "dados/cdd_cesm").rglob("*_DM_*.jpg")}
dev = torch.device("cuda")
modelos = [M.carregar(M.ClassificadorMammoCLIP(), BASE / f"MARIA/modelo/modelo_patologia/mammoclip512_dobra_{k}.pth", dev) for k in range(1, 6)]
cal = json.loads((BASE / "MARIA/modelo/calibracao.json").read_text())
M.CONTEXTO["cal"] = cal
rotulo = x["Pathology Classification/ Follow up"]          # rótulo de cada imagem (Benign/Malignant)
linhas = []
with torch.no_grad():
    for r in x.itertuples():
        if r.chave not in maior.index:
            continue
        b = maior.loc[r.chave]
        img = np.asarray(Image.open(arquivos[r.chave[4:]]).convert("L")).astype(np.float32)
        f = b.largura_orig / b.largura
        H, W = img.shape
        x0, y0, x1, y1 = [int(v * f) for v in (b.x0, b.y0, b.x1, b.y1)]
        rec = img[max(0, y0 - 20):min(H, y1 + 20), max(0, x0 - 20):min(W, x1 + 20)]
        p, dp = M.prob_maligno(modelos, rec, dev)
        achado = "calcificação" if "calcif" in str(r.Findings).lower() else "massa" if "mass" in str(r.Findings).lower() else "outro"
        linhas.append({"y": int(rotulo[r.Index] == "Malignant"), "p": p, "p_cal": M.calibrar(p), "idade": r.Age,
                       "equipamento": f"equipamento {r.Machine}", "densidade": str(r._6).strip(), "achado": achado})
d = pd.DataFrame(linhas)
d["faixa_etaria"] = pd.cut(d.idade, [0, 39, 49, 59, 69, 200], labels=["< 40", "40–49", "50–59", "60–69", "≥ 70"]).astype(str)
d["densidade"] = d.densidade.map({"A": "1 (A)", "B": "2 (B)", "C": "3 (C)", "D": "4 (D)"}).fillna("sem densidade")

def met(g):
    if g.y.nunique() < 2 or len(g) < 15:
        return None
    pred = g.p >= 0.5
    return {"n": int(len(g)), "malignos": int(g.y.sum()), "auc": float(roc_auc_score(g.y, g.p)),
            "sens": float((pred & (g.y == 1)).sum() / max(1, (g.y == 1).sum())),
            "espec": float((~pred & (g.y == 0)).sum() / max(1, (g.y == 0).sum())),
            "p_cal_media_malignos": float(g.p_cal[g.y == 1].mean()), "p_cal_media_benignos": float(g.p_cal[g.y == 0].mean())}

saida = {"base": "CDD-CESM (validação externa da patologia, imagens com lesão)", "geral": met(d), "subgrupos": {}}
for col, nome in (("faixa_etaria", "Faixa etária"), ("equipamento", "Equipamento"), ("densidade", "Densidade"), ("achado", "Tipo de achado")):
    saida["subgrupos"][nome] = {str(k): v for k, g in d.groupby(col) if (v := met(g))}
# calibração no CDD (mostra que o limiar/probabilidade não transferem)
faixas = np.clip((d.p_cal * 10).astype(int), 0, 9)
saida["calibracao"] = [{"p_media": float(d.p_cal[faixas == k].mean()), "maligno_observado": float(d.y[faixas == k].mean()),
                        "n": int((faixas == k).sum())} for k in range(10) if (faixas == k).sum() >= 5]
arq = BASE / "MARIA/modelo/desempenho.json"
D = json.loads(arq.read_text(encoding="utf-8")); D["subgrupos_externos"] = saida
arq.write_text(json.dumps(D, ensure_ascii=False), encoding="utf-8")
print(json.dumps(saida["geral"], ensure_ascii=False))
for k, v in saida["subgrupos"].items():
    print(k, {kk: (vv["n"], round(vv["auc"], 3), round(vv["sens"], 2), round(vv["espec"], 2)) for kk, vv in v.items()})
