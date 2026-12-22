"""
Gera MARIA/modelo/desempenho.json: números e curvas que a aba "Sobre o modelo" do dashboard mostra.
Precisa dos dados e logs de treino (só existem nesta máquina); o projeto leva apenas o JSON gerado.

Fontes:
  patologia : modelo_patologia/resultados/treino_atributos_cdd.log (curvas das 5 dobras do modelo em uso)
              modelo_patologia/resultados/atributos_cdd/oof.csv (previsões fora da dobra, sem os pacientes
              do teste oficial = estimativa sem vazamento)
  achado    : treinos/experimentos_patologia/treino_recorte.log (curvas) + avaliação no teste oficial do CBIS-DDSM (recalculada)
  detector  : modelo_deteccao/treino_deteccao_cdd.log + avaliacao_deteccao.json (FROC)
  densidade : modelo_densidade/dens768_mammoclip.log (curvas e matriz de confusão do teste)

Uso:  python3 gerar_desempenho.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

BASE = Path.home() / "MARIA"
ARQ = BASE / "treinos"
APAGAR = BASE / "treinos/experimentos_patologia"
PROJETO = BASE / "MARIA"
CBIS = Path.home() / "CBIS_DDSM"


def ler_log(p):
    return Path(p).read_text(encoding="utf-8", errors="replace").replace("\r", "\n")


def roc_reduzida(y, p, n=60):
    fpr, tpr, _ = roc_curve(y, p)
    idx = np.unique(np.linspace(0, len(fpr) - 1, min(n, len(fpr))).astype(int))
    return {"fpr": [round(float(v), 4) for v in fpr[idx]], "tpr": [round(float(v), 4) for v in tpr[idx]]}


def matriz(y, pred, k):
    m = np.zeros((k, k), int)
    for a, b in zip(y, pred):
        m[int(a), int(b)] += 1
    return m.tolist()


def patologia():
    txt = ler_log(ARQ / "modelo_patologia/resultados/treino_atributos_cdd.log")
    curvas = [{"dobra": int(d), "epoca": int(e), "perda_treino": float(pt), "acc_val": float(a) / 100,
               "auc_val": float(auc)}
              for d, e, pt, a, auc in re.findall(
                  r"dobra (\d) época\s+(\d+): perda treino ([\d.]+) \| validação \(EMA\): acc\s+([\d.]+)%\s+AUC ([\d.]+)", txt)]
    oof = pd.read_csv(ARQ / "modelo_patologia/resultados/atributos_cdd/oof.csv")
    teste = set(pd.concat([pd.read_csv(CBIS / f"{t}_case_description_test_set.csv").patient_id for t in ("mass", "calc")]))
    oof = oof[~oof.paciente.isin(teste)]
    y, p = oof.y_patologia.to_numpy(), oof.p_maligno.to_numpy()
    pred = (p >= 0.5).astype(int)
    # calibração (10 faixas de probabilidade)
    faixas = np.clip((p * 10).astype(int), 0, 9)
    calib = [{"faixa": f"{f / 10:.1f}–{(f + 1) / 10:.1f}", "p_media": float(p[faixas == f].mean()),
              "maligno_observado": float(y[faixas == f].mean()), "n": int((faixas == f).sum())}
             for f in range(10) if (faixas == f).any()]
    hist = [{"faixa": f"{f / 10:.1f}–{(f + 1) / 10:.1f}", "classe": nome, "n": int(((faixas == f) & (y == c)).sum())}
            for f in range(10) for c, nome in ((0, "Benigno (verdade)"), (1, "Maligno (verdade)"))]
    por_tipo = {}
    for c, nome in ((0, "Massa"), (1, "Calcificação")):
        m = oof.y_achado.to_numpy() == c
        por_tipo[nome] = {"n": int(m.sum()), "auc": float(roc_auc_score(y[m], p[m])),
                          "acc": float((pred[m] == y[m]).mean())}
    return {"curvas": curvas, "matriz": matriz(y, pred, 2), "classes": ["Benigno", "Maligno"],
            "roc": roc_reduzida(y, p), "auc": float(roc_auc_score(y, p)), "n": int(len(y)),
            "pacientes": int(oof.paciente.nunique()), "calibracao": calib, "histograma": hist, "por_tipo": por_tipo}


def achado():
    txt = ler_log(APAGAR / "treino_recorte.log")
    curvas = []
    for e, bloco in re.findall(r"===== Época (\d+)/\d+ =====(.*?)(?======|\Z)", txt, re.S):
        tr = re.search(r"Treino\s+-> perda: ([\d.]+) \| acc patologia: [\d.]+% \| acc achado: ([\d.]+)%", bloco)
        va = re.search(r"Validação\s+-> perda: ([\d.]+) \| acc patologia: [\d.]+% \| acc achado: ([\d.]+)%", bloco)
        if tr and va:
            curvas.append({"epoca": int(e), "perda_treino": float(tr[1]), "perda_val": float(va[1]),
                           "acc_treino": float(tr[2]) / 100, "acc_val": float(va[2]) / 100})
    # avaliação no teste oficial (recortes do cache do retreino), com TTA, igual ao maria.py
    import torch
    import torch.nn.functional as F
    from PIL import Image
    sys.path.insert(0, str(PROJETO / "modelo"))
    sys.argv = ["x"]
    import maria as M
    z = np.load(BASE / "dados/preparados/cache_retreino" / "recortes_achado_224.npz")
    imgs, ys, divs = z["img"], z["y"], z["divisao"]
    idx = np.where(divs == "teste")[0]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = M.carregar(M.MultiTaskResNet50(), PROJETO / "modelo/modelo_achado/resnet50_multitask_mama_do_zero.pth", dev)
    ps = []
    with torch.no_grad():
        for i in range(0, len(idx), 64):
            lote = []
            for j in idx[i:i + 64]:
                img = Image.fromarray(imgs[j]).convert("RGB")
                lote.append(torch.stack([M.BASE_ACHADO(v) for v in (
                    img, img.transpose(Image.FLIP_LEFT_RIGHT), img.transpose(Image.FLIP_TOP_BOTTOM),
                    img.rotate(10), img.rotate(-10))]))
            x = torch.cat(lote).to(dev)
            ps.append(F.softmax(m(x), 1)[:, 1].view(-1, 5).mean(1).cpu())
    p = torch.cat(ps).numpy()
    y = ys[idx]
    return {"curvas": curvas, "matriz": matriz(y, (p >= 0.5).astype(int), 2),
            "classes": ["Massa/Nódulo", "Microcalcificação"], "roc": roc_reduzida(y, p),
            "auc": float(roc_auc_score(y, p)), "n": int(len(y))}


def detector():
    txt = ler_log(ARQ / "modelo_deteccao" / "treino_deteccao_cdd.log")
    curvas = []
    for e, perda, rest in re.findall(r"época\s+(\d+)/\d+\s+perda ([\d.]+)\s+val (.*?)\s+\(\d+s\)", txt):
        vals = dict(re.findall(r"([\d.]+)FP:([\d.]+)%", rest))
        curvas.append({"epoca": int(e), "perda_treino": float(perda),
                       **{f"sens_val_{k}fp": float(v) / 100 for k, v in vals.items()}})
    av = json.loads((ARQ / "modelo_deteccao" / "avaliacao_deteccao.json").read_text())["detector_lesao_cdd"]
    froc = {nome: av[chave]["froc"] for nome, chave in (("CBIS-DDSM (filme)", "CBIS teste (com lesão)"),
                                                        ("CDD-CESM (digital)", "CDD teste (com lesão)"))}
    # caixas falsas em exames normais no limiar em uso (0,50), medidas pelo mesmo caminho do maria.py
    normais = {"limiar": 0.5, "todos": {"n": 131, "fp_por_exame": 0.93, "com_caixa": 0.59},
               "densa (3-4)": {"n": 91, "fp_por_exame": 1.11, "com_caixa": 0.69},
               "não densa (1-2)": {"n": 39, "fp_por_exame": 0.51, "com_caixa": 0.33}}
    pontos = [{"limiar": 0.30, "filme": 0.64, "digital": 0.62, "fp_normal": 1.67},
              {"limiar": 0.50, "filme": 0.592, "digital": 0.554, "fp_normal": 0.93},
              {"limiar": 0.70, "filme": 0.50, "digital": 0.49, "fp_normal": 0.40}]
    return {"curvas": curvas, "froc": froc, "normais": normais, "pontos": pontos}


def densidade():
    txt = ler_log(ARQ / "modelo_densidade" / "dens768_mammoclip.log")   # Mammo-CLIP, em uso desde 20/11/2026
    curvas = [{"epoca": int(e), "perda_treino": float(pt), "acc_val": float(a) / 100, "kappa_val": float(k),
               "densa_val": float(dn) / 100, "dens4_val": float(d4) / 100}
              for e, pt, a, k, dn, d4 in re.findall(
                  r"época\s+(\d+)/\d+\s+perda ([\d.]+)\s+val acc ([\d.]+)%\s+kappa ([\d.]+)\s+densa×não ([\d.]+)%\s+"
                  r"sens\.dens4 ([\d.]+)%", txt)]
    bloco = txt.split("matriz de confusão do teste")[1]
    linhas = re.findall(r"\[\s*\[?([\d\s]+)\]", bloco)[:4]
    mat = [[int(v) for v in linha.split()] for linha in linhas]
    return {"curvas": curvas, "matriz": mat, "classes": ["1 (A)", "2 (B)", "3 (C)", "4 (D)"]}


if __name__ == "__main__":
    saida = {"gerado_em": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
             "patologia": patologia(), "achado": achado(), "detector": detector(), "densidade": densidade()}
    destino = PROJETO / "modelo" / "desempenho.json"
    destino.write_text(json.dumps(saida, ensure_ascii=False), encoding="utf-8")
    print(f"✅ {destino} ({destino.stat().st_size / 1024:.0f} KB)")
    for k in ("patologia", "achado", "detector", "densidade"):
        d = saida[k]
        print(f"   {k:<10} curvas: {len(d['curvas'])} pontos" + (f" | matriz: {d['matriz']}" if "matriz" in d else "")
              + (f" | AUC {d['auc']:.3f} (n={d['n']})" if "auc" in d else ""))
