"""
Teste EXTERNO da patologia no CMMD (Chinese Mammography Database; TCIA, CC BY 4.0; doi:10.7937/tcia.eqde-4b16).
Mamografia digital da China, 1.775 pacientes, rótulo por MAMA confirmado por biópsia (benigno/maligno).
Nenhuma imagem do CMMD foi usada no treino de nenhum modelo do MARIA.

O CMMD NÃO marca onde está a lesão. Por isso o teste mede o CAMINHO COMPLETO do MARIA para mamografias sem
marcação (o mesmo do maria.py): o detector procura lesões em cada imagem, cada caixa é recortada (+20 px) e
classificada pela patologia (5 redes + TTA), e a mama recebe a MAIOR P(maligno) entre as caixas das suas imagens
(sem caixa = 0). Também mostra a P da "caixa principal" (a de maior confiança do detector).

Etapa 1 (uma vez; cache em resultados/recortes_cmmd.npz): detector + recorte (formato do maria.py) + janela de
contexto (formato do modelo "contexto") de cada caixa.  Etapa 2: qualquer conjunto de patologias, nas MESMAS caixas.

Uso:
  python3 avaliar_cmmd.py                                 (em uso × anterior)
  python3 avaliar_cmmd.py --pato "novo=~/MARIA/treinos/modelo_patologia/resultados/atributos_cdd" \
                          --pato "contexto=~/MARIA/treinos/experimentos_patologia/kfold_mc_contexto_512_final@contexto"
  (nome=pasta com 5 pesos; "@contexto" = o modelo recebe a janela de contexto em vez do recorte)
  --limite N  só os N primeiros pacientes (teste rápido; não grava o cache)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from sklearn.metrics import roc_auc_score

H = Path.home()
DADOS = H / "MARIA/dados/cmmd"
PROJETO = H / "MARIA/MARIA"
AQUI = Path(__file__).resolve().parent
SAIDA = AQUI / "resultados"
PRECISAO = "fp16"          # inferência rápida; P difere até ~0,01 do maria.py (também pela TTA na GPU), igual p/ todos os modelos


def pesos_da_pasta(pasta):
    pasta = Path(pasta).expanduser()
    for padrao in ("mammoclip512_dobra_{k}.pth", "modelo_dobra_{k}_maria.pth", "modelo_dobra_{k}.pth"):
        arqs = [pasta / padrao.format(k=k) for k in range(1, 6)]
        if all(a.is_file() for a in arqs):
            return arqs
    raise SystemExit(f"❌ {pasta}: não achei os 5 pesos")


def carregar_pato(pasta, M, dev):
    modelos = []
    for a in pesos_da_pasta(pasta):
        sd = torch.load(a, map_location=dev)
        sd = {k: v for k, v in sd.items() if not k.startswith("aux.")}     # cabeças auxiliares (treino) fora
        m = M.ClassificadorMammoCLIP()
        m.load_state_dict(sd, strict=True)
        modelos.append(m.to(dev).eval())
    return modelos


@torch.no_grad()
def p_tela(modelos, telas, M, dev, lote=48):
    """telas uint8 (N, 512, 512) já no formato de entrada -> P(maligno) média das redes, com o TTA do maria.py.
    Precisão: PRECISAO (fp32 = igual ao maria.py). TTA feito na GPU."""
    out = []
    amp = dev.type == "cuda" and PRECISAO == "fp16"
    for m in modelos:
        m.to(memory_format=torch.channels_last)
    for i in range(0, len(telas), lote):
        x = torch.from_numpy(telas[i:i + lote]).to(dev).float().div_(255.0).unsqueeze(1)   # TTA na GPU
        vistas = [M.tta(x[j:j + 1]) for j in range(len(x))]                 # (5,1,S,S) por imagem
        b = TF.normalize(torch.cat(vistas).repeat(1, 3, 1, 1), M.MEDIA, M.DESVIO)
        b = b.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
            ps = torch.stack([F.softmax(m(b).float(), 1)[:, 1] for m in modelos])  # (redes, n*5)
        out.append(ps.float().mean(0).view(len(x), 5).mean(1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def etapa1(M, dev, limite):
    sys.path.insert(0, str(H / "MARIA/treinos/experimentos_patologia"))
    sys.path.insert(0, str(H / "MARIA/treinos/modelo_patologia/legado"))   # maria_v2_nucleo (compilado)
    import maria_contexto_nucleo as N  # janela de contexto (mesma do treino do modelo "contexto")
    detector = M.DetectorLesao(PROJETO / "modelo/modelo_deteccao", dev)
    pacientes = sorted(p.name for p in (DADOS / "imagens").iterdir()
                       if p.is_dir() and any((s / ".ok").is_file() for s in p.iterdir()))
    if limite:
        pacientes = pacientes[:limite]
    linhas, rec, ctx, t0 = [], [], [], time.time()
    with torch.no_grad():
        for n, pac in enumerate(pacientes, 1):
            for arq in sorted((DADOS / "imagens" / pac).glob("*/*.dcm")):
                lado = str(pydicom.dcmread(arq, stop_before_pixels=True).get("ImageLaterality", "")).upper()
                try:
                    arr, _ = M.ler_imagem(str(arq))
                except Exception as e:
                    print(f"   ⚠️  {arq.name}: {e}")
                    continue
                Hh, W = arr.shape
                img_u8 = None
                for x0, y0, x1, y1, sc in detector.detectar(arr, detector.limiar):
                    m = M.MARGEM_RECORTE
                    cx0, cy0 = max(0, int(x0) - m), max(0, int(y0) - m)
                    cx1, cy1 = min(W, int(np.ceil(x1)) + m), min(Hh, int(np.ceil(y1)) + m)
                    rec.append(M.entrada_patologia(arr[cy0:cy1, cx0:cx1]))
                    if img_u8 is None:
                        img_u8 = N.normalizar_mamografia(arr)
                    ctx.append(N.janela_contexto(img_u8, (y0, x0, y1, x1), 512, 0.30)[0])
                    linhas.append({"mama": f"{pac}_{lado}", "paciente": pac, "imagem": f"{arq.parent.name}/{arq.name}",
                                   "score_det": float(sc), "x0": x0, "y0": y0, "x1": x1, "y1": y1})
            if n % 100 == 0 or n == len(pacientes):
                print(f"   {n}/{len(pacientes)} pacientes | {len(linhas)} caixas | {(time.time() - t0) / 60:.0f} min",
                      flush=True)
    return pacientes, pd.DataFrame(linhas), np.stack(rec), np.stack(ctx), detector.limiar


def boot_auc(y, p, grupos, n=2000, p2=None):
    rng = np.random.default_rng(0)
    uni = np.unique(grupos)
    idx = {g: np.where(grupos == g)[0] for g in uni}
    vals = []
    for _ in range(n):
        i = np.concatenate([idx[g] for g in rng.choice(uni, len(uni))])
        if y[i].min() == y[i].max():
            continue
        a = roc_auc_score(y[i], p[i])
        vals.append(a if p2 is None else roc_auc_score(y[i], p2[i]) - a)
    base = roc_auc_score(y, p) if p2 is None else roc_auc_score(y, p2) - roc_auc_score(y, p)
    if not vals:                                   # amostra pequena demais para o bootstrap
        return float(base), float("nan"), float("nan")
    return float(base), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limite", type=int, default=0)
    ap.add_argument("--pato", action="append", default=[], help='nome=pasta[@contexto] (pode repetir)')
    ap.add_argument("--sem_padrao", action="store_true", help="não inclui 'em uso' e 'anterior'")
    ap.add_argument("--sem_anterior", action="store_true", help="não inclui a patologia anterior")
    ap.add_argument("--refazer", action="store_true", help="recalcula previsões já guardadas")
    args = ap.parse_args()
    sys.path.insert(0, str(PROJETO / "modelo"))
    sys.argv = sys.argv[:1]
    import maria as M

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    M.CONTEXTO["cal"] = json.loads((PROJETO / "modelo/calibracao.json").read_text(encoding="utf-8"))
    SAIDA.mkdir(exist_ok=True)
    cache = SAIDA / "recortes_cmmd.npz"
    if cache.is_file() and not args.limite:
        z = np.load(cache, allow_pickle=True)
        pacientes, cx, rec, ctx, limiar_det = (list(z["pacientes"]), pd.read_csv(SAIDA / "caixas.csv"), z["rec"],
                                               z["ctx"], float(z["limiar_det"]))
        print(f"📂 cache: {len(pacientes)} pacientes, {len(cx)} caixas", flush=True)
    else:
        pacientes, cx, rec, ctx, limiar_det = etapa1(M, dev, args.limite)
        if not args.limite:
            np.savez(cache, pacientes=np.array(pacientes), rec=rec, ctx=ctx, limiar_det=limiar_det)
            cx.to_csv(SAIDA / "caixas.csv", index=False)

    especs = {}
    if not args.sem_padrao:
        especs["em uso"] = (PROJETO / "modelo/modelo_patologia", "recorte")
        ant = sorted((PROJETO / "modelo/historico").glob("*_patologia_anterior"))
        if ant and not args.sem_anterior:
            especs["anterior"] = (ant[-1] / "modelo_patologia", "recorte")
    for e in args.pato:
        nome, resto = e.split("=", 1)
        pasta, _, entrada = resto.partition("@")
        especs[nome] = (Path(pasta).expanduser(), entrada or "recorte")
    feitas = pd.read_csv(SAIDA / "caixas_previsoes.csv") if (SAIDA / "caixas_previsoes.csv").is_file() and not args.limite else None
    for nome, (pasta, entrada) in especs.items():
        if feitas is not None and f"p_{nome}" in feitas and len(feitas) == len(cx) and not args.refazer:
            cx[f"p_{nome}"] = feitas[f"p_{nome}"].to_numpy()
            print(f"   patologia '{nome}': reaproveitada de caixas_previsoes.csv", flush=True)
            continue
        t0 = time.time()
        cx[f"p_{nome}"] = p_tela(carregar_pato(pasta, M, dev), ctx if entrada == "contexto" else rec, M, dev)
        print(f"   patologia '{nome}' ({entrada}): {(time.time() - t0) / 60:.1f} min", flush=True)
        if not args.limite:     # grava a cada modelo: o resultado parcial já pode ser lido e não se perde
            cx.to_csv(SAIDA / "caixas_previsoes.csv", index=False)
    nomes = list(especs)
    if "em uso" in especs and any(especs[n][1] == "contexto" for n in nomes):
        nc = next(n for n in nomes if especs[n][1] == "contexto")
        cx["p_em uso + contexto (média)"] = (cx["p_em uso"] + cx[f"p_{nc}"]) / 2
        nomes.append("em uso + contexto (média)")

    clin = pd.read_excel(DADOS / "CMMD_clinicaldata_revision.xlsx")
    clin["mama"] = clin.ID1 + "_" + clin.LeftRight
    clin["y"] = (clin.classification == "Malignant").astype(int)
    d = clin[clin.ID1.isin(pacientes)].copy()
    d["caixas"] = d.mama.map(cx.groupby("mama").size()).fillna(0).astype(int)
    principal = cx.loc[cx.groupby("mama")["score_det"].idxmax()].set_index("mama") if len(cx) else None
    for nome in nomes:
        d[f"p_{nome}"] = d.mama.map(cx.groupby("mama")[f"p_{nome}"].max()).fillna(0.0)
        d[f"pprinc_{nome}"] = d.mama.map(principal[f"p_{nome}"]).fillna(0.0)
        d[f"pcal_{nome}"] = [M.calibrar(p) if p > 0 else 0.0 for p in d[f"p_{nome}"]]
    d["faixa"] = pd.cut(d.Age, [0, 39, 49, 59, 69, 200], labels=["< 40", "40–49", "50–59", "60–69", "≥ 70"]).astype(str)
    d.to_csv(SAIDA / "previsoes_por_mama.csv", index=False)
    cx.to_csv(SAIDA / "caixas_previsoes.csv", index=False)

    y, g = d.y.to_numpy(), d.ID1.to_numpy()
    det = (d.caixas > 0).to_numpy()
    rel = {"base": "CMMD (TCIA, CC BY 4.0), mamografia digital, China; rótulo por mama confirmado por biópsia",
           "unidade": "mama (maior P entre as caixas do detector nas imagens da mama; sem caixa = 0)",
           "mamas": int(len(d)), "malignas": int(y.sum()), "pacientes": int(d.ID1.nunique()), "limiar_deteccao": limiar_det,
           "deteccao": {"mamas_malignas_com_caixa": float(det[y == 1].mean()), "mamas_benignas_com_caixa": float(det[y == 0].mean()),
                        "caixas_por_mama": float(d.caixas.mean())}, "modelos": {}}
    print(f"\nCMMD: {len(d)} mamas ({int(y.sum())} malignas) de {d.ID1.nunique()} pacientes")
    print(f"Detector: alguma caixa em {det[y == 1].mean():.0%} das mamas malignas e {det[y == 0].mean():.0%} das "
          f"benignas ({d.caixas.mean():.1f} caixas por mama)")
    for nome in nomes:
        p, pc = d[f"p_{nome}"].to_numpy(), d[f"pcal_{nome}"].to_numpy()
        auc, princ = boot_auc(y, p, g), boot_auc(y, d[f"pprinc_{nome}"].to_numpy(), g)
        alta = pc >= 0.5
        r = {"auc": auc[0], "ic95": auc[1:], "auc_caixa_principal": princ[0], "ic95_caixa_principal": princ[1:],
             "prioridade_alta_sens": float(alta[y == 1].mean()), "prioridade_alta_espec": float(1 - alta[y == 0].mean()),
             "por_achado": {a: {"n": int(len(gg)), "auc": float(roc_auc_score(gg.y, gg[f"p_{nome}"]))}
                            for a, gg in d.groupby("abnormality") if gg.y.nunique() == 2},
             "por_idade": {a: {"n": int(len(gg)), "auc": float(roc_auc_score(gg.y, gg[f"p_{nome}"]))}
                           for a, gg in d.groupby("faixa") if gg.y.nunique() == 2 and len(gg) >= 20},
             "sens_por_subtipo": {a: {"n": int(len(gg)), "sens_prioridade_alta": float((gg[f"pcal_{nome}"] >= 0.5).mean())}
                                  for a, gg in d[d.y == 1].groupby("subtype")}}
        if nome != "em uso" and "em uso" in nomes:
            dl = boot_auc(y, d["p_em uso"].to_numpy(), g, p2=p)
            r["delta_vs_em_uso"] = {"delta_auc": dl[0], "ic95": dl[1:]}
        rel["modelos"][nome] = r
        print(f"\n[{nome}] AUC por mama {auc[0]:.3f} [{auc[1]:.3f}; {auc[2]:.3f}] | caixa principal {princ[0]:.3f} | "
              f"prioridade alta: sens {r['prioridade_alta_sens']:.0%}, espec {r['prioridade_alta_espec']:.0%}"
              + (f" | Δ vs em uso {r['delta_vs_em_uso']['delta_auc']:+.4f} [{r['delta_vs_em_uso']['ic95'][0]:+.4f}; "
                 f"{r['delta_vs_em_uso']['ic95'][1]:+.4f}]" if "delta_vs_em_uso" in r else ""))
        print("   por achado: " + ", ".join(f"{k} {v['auc']:.3f} (n={v['n']})" for k, v in r["por_achado"].items()))
        print("   por idade:  " + ", ".join(f"{k} {v['auc']:.3f} (n={v['n']})" for k, v in r["por_idade"].items()))
        print("   sensibilidade da prioridade alta por subtipo: "
              + ", ".join(f"{k} {v['sens_prioridade_alta']:.0%} (n={v['n']})" for k, v in r["sens_por_subtipo"].items()))
    (SAIDA / ("relatorio.json" if not args.limite else "relatorio_rapido.json")).write_text(
        json.dumps(rel, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n💾 {SAIDA}")


if __name__ == "__main__":
    main()
