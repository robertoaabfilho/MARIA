"""
Comparação externa: GMIC (NYU; Shen et al., Medical Image Analysis 2021; código e pesos públicos, GNU AGPLv3) no CMMD,
nas MESMAS mamas do teste do MARIA (treinos/teste_externo_cmmd). O GMIC olha a mamografia INTEIRA (não depende de
detector) e foi treinado em ~200 mil exames de rastreamento da NYU; nunca viu o CMMD.

Preparo = o do repositório do GMIC (gmic_repo/): corte da mama (maior componente conexo), centro ótimo da janela,
janela 2944 x 1920, normalização por imagem; conjunto das 5 redes publicadas (média), como o "ensemble" do run_model.py.
Adaptações ao CMMD: imagens DICOM de 8 bits, usadas como vêm; orientação igual à do GMIC (esquerda: parede à esquerda),
conferida. Vista (CC/MLO): v1 tratava todas como CC; desde a v2 vem do PatientOrientation do DICOM ("P\\FL"/"A\\FR" =
MLO; "P\\L"/"A\\R" = CC; o CMMD não preenche o ViewPosition). Toda mama do CMMD tem uma CC e uma MLO.
Uso: python3 avaliar_gmic_cmmd.py [N_IMAGENS] [--v1]   (--v1 = como antes, tudo CC, para comparação)
Unidade: mama = média da P(maligno) das suas imagens (como no artigo da NYU); também a máxima.
Saída: resultados/gmic_por_imagem.csv, gmic_por_mama.csv, relatorio.json.
NOTA (20/11/2026): a v2 (vista certa) deu o mesmo AUC da v1 (0,777 × 0,778 nas mamas biopsiadas). A diferença para o
0,825/0,831 publicado vinha do PROTOCOLO: o meta-repositório conta todas as mamas dos exames (as sem achado como não
malignas); assim, o nosso GMIC dá 0,831 [0,817; 0,847] em 2.601 mamas, igual ao artigo (5 redes: 0,831).
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import torch
from sklearn.metrics import roc_auc_score

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI / "gmic_repo"))
from src.constants import PERCENT_T_DICT  # noqa: E402
from src.cropping import crop_mammogram as C  # noqa: E402
from src.data_loading import loading  # noqa: E402
from src.modeling import gmic  # noqa: E402
from src.optimal_centers.get_optimal_centers import extract_center  # noqa: E402

DADOS = Path.home() / "MARIA/dados/cmmd"
CMMD = Path.home() / "MARIA/treinos/teste_externo_cmmd/resultados"
V1 = "--v1" in sys.argv
SAIDA = AQUI / ("resultados" if V1 else "resultados/v2_vista")
PARAMS = {"device_type": "gpu", "gpu_number": 0, "max_crop_noise": (100, 100), "max_crop_size_noise": 100,
          "cam_size": (46, 30), "K": 6, "crop_shape": (256, 256), "post_processing_dim": 256, "num_classes": 2,
          "use_v1_global": False}


def vista_dicom(d):
    """CC ou MLO pelo PatientOrientation (2º valor com F/H = oblíqua)."""
    po = [str(x).upper() for x in (d.get("PatientOrientation") or [])]
    return "MLO" if len(po) == 2 and any(c in po[1] for c in "FH") else "CC"


def ler(arq):
    d = pydicom.dcmread(arq)
    return d.pixel_array.astype(np.float32), str(d.get("ImageLaterality", "")).upper(), \
        ("CC" if V1 else vista_dicom(d))


def preparar(arq):
    """Corte + centro ótimo (CPU, em paralelo). -> (arq, lado, janela de corte, centro) ou (arq, lado, None, erro)."""
    try:
        img, lado, v = ler(arq)
        if lado not in ("L", "R"):
            return arq, lado, None, "sem lateralidade"
        info = C.crop_img_from_largest_connected(img, C.image_orientation("NO", lado), True, 100, 50, 1 / 3)
        t, b, l, r = info[0]
        datum = {"full_view": f"{lado}-{v}", "view": v, "horizontal_flip": "NO",
                 "rightmost_points": info[1], "bottommost_points": info[2]}
        return arq, (lado, v), (t, b, l, r), extract_center(datum, img[t:b, l:r])
    except Exception as e:
        return arq, "", None, str(e)[:120]


def main():
    SAIDA.mkdir(exist_ok=True)
    clin = pd.read_excel(DADOS / "CMMD_clinicaldata_revision.xlsx")
    clin["mama"] = clin.ID1 + "_" + clin.LeftRight
    clin["y"] = (clin.classification == "Malignant").astype(int)
    arquivos = sorted(str(p) for p in (DADOS / "imagens").glob("*/*/*.dcm"))
    nums = [a for a in sys.argv[1:] if a.isdigit()]
    lim = int(nums[0]) if nums else 0
    SAIDA.mkdir(parents=True, exist_ok=True)
    if lim:
        arquivos = arquivos[:lim]
    print(f"{len(arquivos)} imagens", flush=True)
    t0 = time.time()
    with Pool(16) as pool:
        prep = pool.map(preparar, arquivos, chunksize=8)
    falhas = [(a, e) for a, _, j, e in prep if j is None]
    print(f"preparo: {(time.time() - t0) / 60:.1f} min | falhas: {len(falhas)}", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modelos = []
    for k in range(1, 6):
        p = dict(PARAMS, percent_t=PERCENT_T_DICT[str(k)])
        m = gmic.GMIC(p)
        m.load_state_dict(torch.load(AQUI / f"gmic_repo/models/sample_model_{k}.p", map_location=dev, weights_only=True),
                          strict=False)
        modelos.append(m.to(dev).eval())
    linhas = []
    with torch.no_grad():
        for i, (arq, lv, jan, centro) in enumerate(prep, 1):
            if jan is None:
                continue
            img, _, _ = ler(arq)
            lado, v = lv
            t, b, l, r = jan
            vista = f"{lado}-{v}"
            x = loading.flip_image(img[t:b, l:r].copy(), vista, "NO")
            x = loading.process_image(x, vista, centro)
            tx = torch.from_numpy(np.ascontiguousarray(x)).float()[None, None].to(dev)
            ps = [m(tx).cpu().numpy()[0] for m in modelos]          # [benigno, maligno] por rede
            pac = Path(arq).parent.parent.name
            linhas.append({"paciente": pac, "mama": f"{pac}_{lado}", "vista": v, "imagem": f"{Path(arq).parent.name}/{Path(arq).name}",
                           "p_maligno": float(np.mean([q[1] for q in ps])), "p_benigno": float(np.mean([q[0] for q in ps]))})
            if i % 500 == 0:
                print(f"   {i}/{len(prep)} imagens | {(time.time() - t0) / 60:.0f} min", flush=True)
    im = pd.DataFrame(linhas)
    im.to_csv(SAIDA / "gmic_por_imagem.csv", index=False)
    g = im.groupby("mama")["p_maligno"]
    d = clin.copy()
    d["gmic_media"], d["gmic_max"] = d.mama.map(g.mean()), d.mama.map(g.max())
    maria = pd.read_csv(CMMD / "previsoes_por_mama.csv")
    cx = pd.read_csv(CMMD / "caixas_previsoes.csv")
    cx["p_maria"] = cx[["p_item2_cdd", "p_contexto"]].mean(axis=1)
    d["maria"] = d.mama.map(cx.groupby("mama")["p_maria"].max()).fillna(0.0)
    d = d[d.mama.isin(maria.mama) & d.gmic_media.notna()]
    d.to_csv(SAIDA / "gmic_por_mama.csv", index=False)
    y, grupos = d.y.to_numpy(), d.ID1.to_numpy()

    def boot(p, p2=None, n=2000):
        rng = np.random.default_rng(0)
        uni = np.unique(grupos)
        idx = {u: np.where(grupos == u)[0] for u in uni}
        v = []
        for _ in range(n):
            s = np.concatenate([idx[u] for u in rng.choice(uni, len(uni))])
            a = roc_auc_score(y[s], p[s])
            v.append(a if p2 is None else roc_auc_score(y[s], p2[s]) - a)
        base = roc_auc_score(y, p) if p2 is None else roc_auc_score(y, p2) - roc_auc_score(y, p)
        return float(base), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

    rel = {"mamas": int(len(d)), "malignas": int(y.sum()), "imagens": int(len(im)), "falhas_preparo": len(falhas)}
    for nome, col in (("GMIC (média das imagens)", "gmic_media"), ("GMIC (máxima)", "gmic_max"), ("MARIA (em uso)", "maria")):
        rel[nome] = boot(d[col].to_numpy())
    rel["GMIC (média) − MARIA"] = boot(d["maria"].to_numpy(), d["gmic_media"].to_numpy())
    rel["média GMIC + MARIA − GMIC"] = boot(d["gmic_media"].to_numpy(),
                                            ((d.gmic_media.rank(pct=True) + d.maria.rank(pct=True)) / 2).to_numpy())
    for a, gg in d.groupby("abnormality"):
        rel.setdefault("por_achado", {})[a] = {c: float(roc_auc_score(gg.y, gg[c])) for c in ("gmic_media", "maria")}
    (SAIDA / "relatorio.json").write_text(json.dumps(rel, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rel, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
