"""
================================================================================
 EMBED (subconjunto aberto, 2D) -> recortes com contexto, no mesmo formato do gerar_contexto.py
================================================================================
O EMBED é de mamografia DIGITAL (CBIS-DDSM é filme digitalizado). Aqui ele serve de dado de TREINO extra para
o modelo aprender padrões que valem nas duas fontes. Acesso: o registro da AWS lista o EMBED como "Controlled
Access" (solicitar em data.hitilab.com) e a licença é própria: leia e cumpra antes de usar.

Estrutura esperada (README do EMBED_Open_Data):
    <raiz_imagens>/<cohort>/<paciente>/<estudo>/<SOPInstanceUID>.dcm
    tables/EMBED_OpenData_clinical.csv   (1 linha por achado: asses, side, massshape, calcfind, path_severity...)
    tables/EMBED_OpenData_metadata.csv   (1 linha por imagem: anon_dicom_path, ROI_coords, num_roi, match_level...)
path_severity: 0 câncer invasivo | 1 câncer não invasivo | 2 alto risco | 3 limítrofe | 4 benigno | 5 negativo | 6 não-mama.
ROI_coords: lista de caixas [ymin, xmin, ymax, xmax] (pixels da imagem).

REGRAS (conservadoras, para não colocar ruído de rótulo):
  - só imagem 2D, campo total (spot_mag == 0), com ROI, match_level == 1 (--aceitar_match2 para incluir o 2);
  - lado do achado L/R (achado "B" é ambíguo e fica de fora);
  - rótulo: MALIGNO = path_severity 0 ou 1; BENIGNO = 4 (e 5 se --benignos 4,5); 2, 3 e 6 ficam de fora;
  - exame+lado com achados de classes MISTURADAS (benigno e maligno) é descartado (não dá para saber qual é a ROI);
  - achado (aux.): calcificação se há 'calcfind', massa se há 'massshape', senão desconhecido (-100, ignorado no treino).

USO:
  1) python3 preparar_embed.py --raiz_imagens DIR --tabelas DIR --so_inspecionar     (só relata o que há)
  2) python3 preparar_embed.py --raiz_imagens DIR --tabelas DIR                       (gera o .npz)
O tamanho do pixel da saída é igual ao do CBIS (--mm_saida 0,1667 mm ≈ 0,05 mm/0,30). Se o DICOM não tiver
PixelSpacing/ImagerPixelSpacing, a imagem é pulada. Este script NÃO foi testado com os dados reais do EMBED.
================================================================================
"""
import argparse
import ast
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pydicom
from tqdm import tqdm

PASTA = Path(__file__).resolve().parent
for cand in (PASTA / "modelo", PASTA):
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

import maria_contexto_nucleo as N  # noqa: E402


def ler_csv(caminho):
    with open(caminho, newline="", encoding="utf-8", errors="replace") as f:
        return list(csv.DictReader(f))


def vazio(v):
    return v is None or str(v).strip() in ("", "nan", "NaN", "None", "[]", "NA")


def parse_rois(txt):
    """'[[ymin, xmin, ymax, xmax], ...]' -> lista de tuplas de int."""
    if vazio(txt):
        return []
    try:
        v = ast.literal_eval(str(txt).replace("(", "[").replace(")", "]"))
    except Exception:
        return []
    if v and not isinstance(v[0], (list, tuple)):
        v = [v]
    out = []
    for b in v:
        try:
            y0, x0, y1, x1 = [int(round(float(t))) for t in b][:4]
            if y1 > y0 and x1 > x0:
                out.append((y0, x0, y1, x1))
        except Exception:
            pass
    return out


def inspecionar(clin, meta):
    print(f"clínica: {len(clin)} linhas | metadados: {len(meta)} linhas")
    for nome, tab, col in [("path_severity", clin, "path_severity"), ("side", clin, "side"), ("asses", clin, "asses"),
                           ("FinalImageType", meta, "FinalImageType"), ("spot_mag", meta, "spot_mag"),
                           ("match_level", meta, "match_level"), ("num_roi", meta, "num_roi")]:
        if tab and col in tab[0]:
            print(f"  {nome:<16}", dict(Counter(str(r[col]) for r in tab).most_common(8)))
        else:
            print(f"  {nome:<16} (coluna ausente)")
    com_roi = sum(1 for r in meta if parse_rois(r.get("ROI_coords")))
    print(f"  imagens com ROI_coords legível: {com_roi}")


def montar(clin, meta, benignos=(4,), aceitar_match2=False):
    """Devolve lista de dict(rel_path, pac, y_pat, y_ach, rois) e um Counter de descartes."""
    desc = Counter()
    grupos = {}
    for r in clin:
        side = str(r.get("side", "")).strip().upper()
        if side not in ("L", "R"):
            desc["achado_lado_B_ou_vazio"] += 1
            continue
        try:
            sev = int(float(r.get("path_severity")))
        except Exception:
            desc["sem_patologia"] += 1
            continue
        if sev in (0, 1):
            y = 1
        elif sev in benignos:
            y = 0
        else:
            desc[f"path_severity_{sev}_fora"] += 1
            continue
        chave = (r["empi_anon"], r["acc_anon"], side)
        g = grupos.setdefault(chave, {"y": set(), "calc": False, "massa": False})
        g["y"].add(y)
        g["calc"] |= not vazio(r.get("calcfind"))
        g["massa"] |= not vazio(r.get("massshape"))
    rotulo = {}
    for chave, g in grupos.items():
        if len(g["y"]) != 1:
            desc["exame_lado_com_classes_mistas"] += 1
            continue
        y_ach = 1 if (g["calc"] and not g["massa"]) else 0 if (g["massa"] and not g["calc"]) else -100
        rotulo[chave] = (next(iter(g["y"])), y_ach)

    amostras = []
    for r in meta:
        if str(r.get("FinalImageType", "2D")).strip() != "2D":
            desc["nao_2D"] += 1
            continue
        if str(r.get("spot_mag", "0")).strip() not in ("0", "0.0"):
            desc["spot_ou_magnificacao"] += 1
            continue
        lado = str(r.get("ImageLateralityFinal", "")).strip().upper()
        chave = (r.get("empi_anon"), r.get("acc_anon"), lado)
        if chave not in rotulo:
            continue
        if not aceitar_match2 and str(r.get("match_level", "1")).strip() not in ("1", "1.0"):
            desc["match_level_2"] += 1
            continue
        rois = parse_rois(r.get("ROI_coords"))
        if not rois:
            desc["sem_roi"] += 1
            continue
        y_pat, y_ach = rotulo[chave]
        amostras.append({"rel_path": r["anon_dicom_path"], "pac": f"EMBED_{r['empi_anon']}",
                         "y_pat": y_pat, "y_ach": y_ach, "rois": rois})
    return amostras, desc


def espacamento_mm(ds):
    for tag in ("PixelSpacing", "ImagerPixelSpacing"):
        v = getattr(ds, tag, None)
        if v is not None:
            try:
                return float(v[0])
            except Exception:
                pass
    return None


def resolver_caminho(raiz, rel):
    rel = str(rel).strip()
    for cand in (Path(raiz) / rel, Path(raiz) / rel.lstrip("./"), Path(raiz) / Path(rel).name):
        if cand.is_file():
            return cand
    partes = Path(rel).parts
    for i in range(len(partes)):
        cand = Path(raiz).joinpath(*partes[i:])
        if cand.is_file():
            return cand
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz_imagens", required=True)
    ap.add_argument("--tabelas", required=True, help="pasta com EMBED_OpenData_clinical.csv e EMBED_OpenData_metadata.csv")
    ap.add_argument("--so_inspecionar", action="store_true")
    ap.add_argument("--benignos", default="4", help="path_severity tratados como benignos (ex.: 4 ou 4,5)")
    ap.add_argument("--aceitar_match2", action="store_true")
    ap.add_argument("--tamanho", type=int, default=512)
    ap.add_argument("--mm_saida", type=float, default=0.1667, help="mm por pixel da imagem de saída (CBIS: ~0,05/0,30)")
    ap.add_argument("--limite", type=int, default=None)
    args = ap.parse_args()

    tab = Path(args.tabelas)
    achar = lambda nome: next((p for p in (tab / f"{nome}.csv", tab / f"{nome}_reduced.csv") if p.is_file()), None)
    pc, pm = achar("EMBED_OpenData_clinical"), achar("EMBED_OpenData_metadata")
    if pc is None or pm is None:
        raise SystemExit(f"❌ Não achei EMBED_OpenData_clinical(.csv) e EMBED_OpenData_metadata(.csv) em {tab}")
    clin, meta = ler_csv(pc), ler_csv(pm)
    inspecionar(clin, meta)
    amostras, desc = montar(clin, meta, tuple(int(x) for x in args.benignos.split(",")), args.aceitar_match2)
    n_roi = sum(len(a["rois"]) for a in amostras)
    print(f"\nImagens candidatas: {len(amostras)} | ROIs: {n_roi} | "
          f"malignas {sum(a['y_pat'] for a in amostras)} imagens")
    for k, v in desc.most_common():
        print(f"   descartado: {k:<34} {v}")
    if args.so_inspecionar:
        lista = sorted({a["rel_path"] for a in amostras})
        (PASTA / "embed_lista_arquivos.txt").write_text("\n".join(lista) + "\n", encoding="utf-8")
        print(f"\n📝 embed_lista_arquivos.txt: {len(lista)} imagens necessárias (baixe só estas, não o conjunto todo).")
        return

    X, y_pat, y_ach, pac, caminhos, area, fator = [], [], [], [], [], [], []
    falhas = Counter()
    for a in tqdm(amostras[:args.limite] if args.limite else amostras, desc="EMBED"):
        cam = resolver_caminho(args.raiz_imagens, a["rel_path"])
        if cam is None:
            falhas["arquivo_nao_encontrado"] += 1
            continue
        try:
            ds = pydicom.dcmread(str(cam), stop_before_pixels=True)
            mm = espacamento_mm(ds)
            if mm is None:
                falhas["sem_espacamento_de_pixel"] += 1
                continue
            img = N.normalizar_mamografia(N.ler_dicom_float(cam))
        except Exception as e:
            falhas[f"erro_leitura:{type(e).__name__}"] += 1
            continue
        escala = mm / args.mm_saida
        for box in a["rois"]:
            H, W = img.shape
            y0, x0, y1, x1 = max(0, box[0]), max(0, box[1]), min(H, box[2]), min(W, box[3])
            if y1 <= y0 or x1 <= x0:
                falhas["roi_fora_da_imagem"] += 1
                continue
            tela, f, _lado, _ct = N.janela_contexto(img, (y0, x0, y1, x1), args.tamanho, escala)
            X.append(tela); y_pat.append(a["y_pat"]); y_ach.append(a["y_ach"]); pac.append(a["pac"])
            caminhos.append(str(cam)); area.append((y1 - y0) * (x1 - x0) * (mm / 0.05) ** 2); fator.append(f)
    print(f"\n✅ {len(X)} recortes com contexto do EMBED.")
    for k, v in falhas.most_common():
        print(f"   falha: {k:<34} {v}")
    if not X:
        raise SystemExit("Nada gerado.")
    n = len(X)
    saida = PASTA / f"embed_contexto_{args.tamanho}.npz"
    np.savez_compressed(saida, X=np.stack(X), area=np.array(area), fator=np.array(fator, dtype=np.float32),
                        ok=np.ones(n, bool), y_pat=np.array(y_pat), y_ach=np.array(y_ach),
                        pac=np.array(pac), caminhos=np.array(caminhos))
    print(f"💾 {saida} | malignos {int(np.sum(y_pat))} de {n} ({np.mean(y_pat) * 100:.1f}%)")


if __name__ == "__main__":
    main()
