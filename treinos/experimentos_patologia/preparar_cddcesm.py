#!/usr/bin/env python3
"""
Adaptador do CDD-CESM (TCIA, DOI 10.7937/29kw-ae92, CC BY 4.0 + política de uso do TCIA) para VALIDAÇÃO EXTERNA.
Usa só as imagens de BAIXA ENERGIA (DM = mamografia digital comum). Gera, para as MESMAS lesões, dois conjuntos:
  - recorte  : lesão recortada (caixa da segmentação + margem)    -> modelo de recorte
  - contexto : janela da mamografia inteira centrada na lesão     -> modelo com contexto

PASSO 0 (sempre primeiro) — conferir o que há nos arquivos:
    python3 preparar_cddcesm.py --pasta_imagens CDD-CESM --segmentacoes <csv> --anotacoes <xlsx> --inspecionar

PASSO 1 — gerar:
    python3 preparar_cddcesm.py --pasta_imagens CDD-CESM --segmentacoes <csv> --anotacoes <xlsx> --pitch_um 100

  --pasta_imagens  pasta com os JPEG (varre recursivamente, aceita os ZIPs já extraídos)
  --segmentacoes   Radiology_hand_drawn_segmentations_v2.csv (formato de exportação do VGG Image Annotator)
  --anotacoes      Radiology manual annotations.xlsx (rótulo benigno/maligno); opcional se o rótulo estiver no CSV de segmentação
  --pitch_um       tamanho do pixel em micrômetros (CBIS-DDSM ≈ 50). O JPEG não traz esse dado: use o do fabricante
                   (GE Senographe ≈ 100, Hologic Selenia ≈ 70) e rode as duas opções como ANÁLISE DE SENSIBILIDADE.
                   Escala usada: contexto = 0,30 × pitch/50 ; recorte = 1,0 × pitch/50 (mesmo tamanho físico do treino).
  Se o script não achar sozinho a coluna do nome da imagem ou do rótulo, use --col_imagem e --col_rotulo.

Saídas: cddcesm_recorte_<pitch>.npz, cddcesm_contexto_<pitch>.npz (mesmo esquema do cache do v2) e cddcesm_resumo.csv.
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

PASTA = Path(__file__).resolve().parent
for cand in (PASTA / "modelo", PASTA):
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

# o núcleo de contexto importa pydicom; aqui só precisamos das funções de janela/normalização
try:
    import maria_contexto_nucleo as N
    import maria_v2_nucleo as nucleo
except Exception as e:  # pragma: no cover
    raise SystemExit(f"❌ Não consegui importar o núcleo do projeto ({e}). Rode da pasta ~/MARIA.3.")

PITCH_CBIS_UM = 50.0
ESCALA_CONTEXTO_CBIS = 0.30
ESCALA_RECORTE_CBIS = 1.0


# -----------------------------------------------------------------------------
# Leitura das tabelas
# -----------------------------------------------------------------------------

def ler_tabela(caminho):
    """CSV ou XLSX -> lista de dict. No XLSX junta todas as abas (acrescenta '_aba')."""
    caminho = Path(caminho)
    if caminho.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
        import openpyxl
        wb = openpyxl.load_workbook(caminho, read_only=True, data_only=True)
        linhas = []
        for ws in wb.worksheets:
            it = ws.iter_rows(values_only=True)
            try:
                cab = [str(c).strip() if c is not None else "" for c in next(it)]
            except StopIteration:
                continue
            for r in it:
                d = {cab[i]: r[i] for i in range(min(len(cab), len(r))) if cab[i]}
                if any(v is not None for v in d.values()):
                    d["_aba"] = ws.title
                    linhas.append(d)
        return linhas
    with open(caminho, newline="", encoding="utf-8-sig") as f:
        amostra = f.read(4096)
        f.seek(0)
        try:
            dialeto = csv.Sniffer().sniff(amostra, delimiters=",;\t")
        except csv.Error:
            dialeto = csv.excel
        return [{(k or "").strip(): v for k, v in l.items()} for l in csv.DictReader(f, dialect=dialeto)]


def achar_coluna(linhas, dica_regex, exigir_valores=None):
    cols = list(linhas[0].keys()) if linhas else []
    for c in cols:
        if re.search(dica_regex, c, re.I):
            return c
    return None


def inspecionar(nome, linhas):
    print(f"\n=== {nome}: {len(linhas)} linhas ===")
    if not linhas:
        return
    cols = list(linhas[0].keys())
    print("colunas:", cols)
    for c in cols:
        valores = [str(l.get(c)) for l in linhas if l.get(c) not in (None, "")]
        distintos = Counter(valores)
        if 0 < len(distintos) <= 12:
            print(f"  {c!r}: {dict(distintos)}")
        else:
            print(f"  {c!r}: {len(distintos)} valores distintos | ex.: {valores[:2]}")
    print("primeiras linhas:")
    for l in linhas[:3]:
        print("  ", {k: (str(v)[:80]) for k, v in l.items()})


# -----------------------------------------------------------------------------
# Segmentações (VIA)
# -----------------------------------------------------------------------------

def caixa_da_regiao(attr):
    """region_shape_attributes (dict) -> (y0, x0, y1, x1) em pixels, ou None."""
    forma = attr.get("name")
    if forma == "polygon" or forma == "polyline":
        xs, ys = attr.get("all_points_x"), attr.get("all_points_y")
        if not xs or not ys:
            return None
        return float(min(ys)), float(min(xs)), float(max(ys)), float(max(xs))
    if forma == "rect":
        x, y, w, h = attr["x"], attr["y"], attr["width"], attr["height"]
        return float(y), float(x), float(y + h), float(x + w)
    if forma == "ellipse":
        cx, cy, rx, ry = attr["cx"], attr["cy"], attr["rx"], attr["ry"]
        return float(cy - ry), float(cx - rx), float(cy + ry), float(cx + rx)
    if forma == "circle":
        cx, cy, r = attr["cx"], attr["cy"], attr["r"]
        return float(cy - r), float(cx - r), float(cy + r), float(cx + r)
    return None


def _json(txt):
    if isinstance(txt, dict):
        return txt
    try:
        return json.loads(txt) if txt not in (None, "") else {}
    except Exception:
        try:
            return json.loads(str(txt).replace('""', '"'))
        except Exception:
            return {}


def chave_imagem(nome):
    """'P12_L_DM_CC.jpg' -> ('P12','L','CC') ; devolve também o tipo (DM/CM)."""
    m = re.search(r"P\s*(\d+)[_\-\s]*([LR])[_\-\s]*(DM|CM)[_\-\s]*(CC|MLO)", str(nome), re.I)
    if not m:
        return None, None
    pac, lado, tipo, vista = m.group(1), m.group(2).upper(), m.group(3).upper(), m.group(4).upper()
    return (f"P{int(pac)}", lado, vista), tipo


def rotulo_de_texto(txt):
    t = str(txt).lower()
    if "malig" in t:
        return 1
    if "benign" in t or "benig" in t:
        return 0
    return None


def carregar_segmentacoes(linhas, col_imagem=None):
    col_img = col_imagem or achar_coluna(linhas, r"file.?name|image|img|^#")
    col_forma = achar_coluna(linhas, r"region_shape")
    col_attr = achar_coluna(linhas, r"region_attributes")
    if not (col_img and col_forma):
        raise SystemExit(f"❌ Não achei a coluna do nome da imagem ({col_img}) / das formas ({col_forma}) na segmentação. "
                         f"Use --inspecionar e --col_imagem.")
    por_chave = {}
    for l in linhas:
        chave, tipo = chave_imagem(l[col_img])
        if chave is None:
            continue
        caixa = caixa_da_regiao(_json(l[col_forma]))
        if caixa is None:
            continue
        rot = None
        if col_attr:
            for v in _json(l.get(col_attr)).values():
                rot = rotulo_de_texto(v) if rot is None else rot
        d = por_chave.setdefault(chave, {"por_tipo": {}, "rotulo_seg": rot})
        d["por_tipo"].setdefault(tipo, []).append(caixa)   # DM e CM têm polígonos próprios: NÃO misturar
        if d["rotulo_seg"] is None:
            d["rotulo_seg"] = rot
    return por_chave


def carregar_rotulos(linhas, col_imagem=None, col_rotulo=None):
    """Rótulo (0 benigno / 1 maligno) por (paciente, lado, vista), vindo da tabela de anotações."""
    col_img = col_imagem or achar_coluna(linhas, r"image.?name|file.?name|image")
    col_rot = col_rotulo or achar_coluna(linhas, r"patholog|classification|class")
    if not (col_img and col_rot):
        raise SystemExit(f"❌ Não achei a coluna do nome da imagem ({col_img}) / do rótulo ({col_rot}) nas anotações. "
                         f"Use --inspecionar e --col_imagem / --col_rotulo.")
    if any(str(l.get("_aba")) == "all" for l in linhas):
        linhas = [l for l in linhas if str(l.get("_aba")) == "all"]
    rot = {}
    for l in linhas:
        chave, _tipo = chave_imagem(l.get(col_img))
        r = rotulo_de_texto(l.get(col_rot))
        if chave is not None and r is not None:
            rot[chave] = r if chave not in rot else max(rot[chave], r)
    return rot


def classificar_achado(texto):
    """Findings -> (tem_massa, tem_calc). 'non mass enhancement' NÃO conta como massa."""
    t = str(texto or "").lower()
    massa = re.search(r"(?<!non )(?<!non-)\bmass", t) is not None or re.search(r"(?<!non )(?<!non-)masses", t) is not None
    calc = "calcif" in t
    return massa, calc


def carregar_achados(linhas, col_imagem=None):
    col_img = col_imagem or achar_coluna(linhas, r"image.?name|file.?name|image")
    col_f = achar_coluna(linhas, r"^findings$") or achar_coluna(linhas, r"finding")
    if not (col_img and col_f):
        return {}
    if any(str(l.get("_aba")) == "all" for l in linhas):
        linhas = [l for l in linhas if str(l.get("_aba")) == "all"]
    out = {}
    for l in linhas:
        chave, tipo = chave_imagem(l.get(col_img))
        if chave is not None and tipo == "DM":
            out[chave] = str(l.get(col_f) or "")
    return out


# -----------------------------------------------------------------------------
# Imagens
# -----------------------------------------------------------------------------

def indexar_imagens(pasta):
    idx = {}
    for p in Path(pasta).rglob("*"):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
            chave, tipo = chave_imagem(p.name)
            if chave is not None:
                idx[(chave, tipo)] = p
    return idx


def ler_cinza(caminho):
    g = np.asarray(Image.open(caminho).convert("L")).astype(np.float32)
    h, w = g.shape
    borda = np.concatenate([g[:, :max(1, w // 50)].ravel(), g[:, -max(1, w // 50):].ravel(), g[:max(1, h // 50), :].ravel()])
    centro = g[h // 4:3 * h // 4, w // 4:3 * w // 4]
    if borda.mean() > centro.mean() and borda.mean() > 100:   # fundo claro -> inverte
        g = g.max() - g
    return g


def recorte_com_margem(img_u8_crop_fonte, caixa, margem):
    y0, x0, y1, x1 = caixa
    h, w = img_u8_crop_fonte.shape
    my, mx = (y1 - y0) * margem, (x1 - x0) * margem
    a, b = max(0, int(np.floor(y0 - my))), max(0, int(np.floor(x0 - mx)))
    c, d = min(h, int(np.ceil(y1 + my))), min(w, int(np.ceil(x1 + mx)))
    return a, b, c, d


def percentis_para_u8(arr, p_baixo=1.0, p_alto=99.0):
    lo, hi = np.percentile(arr, [p_baixo, p_alto])
    if hi <= lo:
        return np.zeros(arr.shape, np.uint8)
    return (np.clip((arr - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


# -----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta_imagens", required=True)
    ap.add_argument("--segmentacoes", required=True)
    ap.add_argument("--anotacoes", default=None)
    ap.add_argument("--inspecionar", action="store_true")
    ap.add_argument("--col_imagem", default=None)
    ap.add_argument("--col_rotulo", default=None)
    ap.add_argument("--pitch_um", type=float, default=100.0)
    ap.add_argument("--tamanho", type=int, default=512)
    ap.add_argument("--margem_recorte", type=float, default=0.15, help="margem em volta da caixa da lesão (fração do lado)")
    ap.add_argument("--regiao", choices=["maior", "uniao"], default="maior",
                    help="mais de uma região na imagem: 'maior' = só a de maior caixa; 'uniao' = caixa que cobre todas")
    ap.add_argument("--todos_achados", action="store_true",
                    help="não filtra por tipo de achado (padrão: só MASSA e/ou CALCIFICAÇÃO, como no CBIS-DDSM; "
                         "distorção, assimetria e realce não-massa ficam de fora)")
    ap.add_argument("--saida", default=str(PASTA))
    args = ap.parse_args()

    seg_linhas = ler_tabela(args.segmentacoes)
    anot_linhas = ler_tabela(args.anotacoes) if args.anotacoes else []
    if args.inspecionar:
        inspecionar("SEGMENTAÇÕES", seg_linhas)
        if anot_linhas:
            inspecionar("ANOTAÇÕES", anot_linhas)
        idx = indexar_imagens(args.pasta_imagens)
        tipos = Counter(t for (_c, t) in idx)
        print(f"\n=== IMAGENS em {args.pasta_imagens}: {len(idx)} reconhecidas pelo padrão P<n>_<L|R>_<DM|CM>_<CC|MLO> | {dict(tipos)}")
        print("exemplos:", [str(p.relative_to(args.pasta_imagens)) for p in list(idx.values())[:3]])
        return

    seg = carregar_segmentacoes(seg_linhas, args.col_imagem)
    rotulos = carregar_rotulos(anot_linhas, args.col_imagem, args.col_rotulo) if anot_linhas else {}
    achados = carregar_achados(anot_linhas, args.col_imagem) if anot_linhas else {}
    idx = indexar_imagens(args.pasta_imagens)
    print(f"📂 {len(seg)} vistas com segmentação (DM e/ou CM) | {len(rotulos)} com rótulo na tabela | {len(idx)} arquivos de imagem")

    esc_ctx = ESCALA_CONTEXTO_CBIS * args.pitch_um / PITCH_CBIS_UM
    esc_rec = ESCALA_RECORTE_CBIS * args.pitch_um / PITCH_CBIS_UM
    print(f"   pixel {args.pitch_um:.0f} µm -> escala do contexto {esc_ctx:.3f} | escala do recorte {esc_rec:.3f}")

    S = args.tamanho
    Xr, Xc, meta, descartes, tamanhos, caixas_tela = [], [], [], Counter(), [], []
    for chave, info in sorted(seg.items()):
        rot = rotulos.get(chave, info["rotulo_seg"])
        if rot is None:
            descartes["sem_rotulo"] += 1
            continue
        caminho = idx.get((chave, "DM"))
        if caminho is None:
            descartes["sem_imagem_DM"] += 1
            continue
        massa, calc = classificar_achado(achados.get(chave, ""))
        if achados and not args.todos_achados and not (massa or calc):
            descartes["achado_nao_massa_nem_calc"] += 1
            continue
        y_ach_i = 1 if (calc and not massa) else (0 if (massa and not calc) else -100)
        g = ler_cinza(caminho)
        h, w = g.shape
        caixas, aviso = info["por_tipo"].get("DM"), ""
        if not caixas:   # só há polígono na imagem subtraída: só vale se as duas imagens tiverem o mesmo tamanho
            cm = idx.get((chave, "CM"))
            if cm is not None and info["por_tipo"].get("CM") and Image.open(cm).size == (w, h):
                caixas, aviso = info["por_tipo"]["CM"], "caixa_da_subtraida"
            else:
                descartes["sem_segmentacao_na_DM"] += 1
                continue
        if args.regiao == "maior":
            caixa = max(caixas, key=lambda c: (c[2] - c[0]) * (c[3] - c[1]))
        else:
            caixa = (min(c[0] for c in caixas), min(c[1] for c in caixas), max(c[2] for c in caixas), max(c[3] for c in caixas))
        caixa = (max(0, caixa[0]), max(0, caixa[1]), min(h, caixa[2]), min(w, caixa[3]))
        if caixa[2] - caixa[0] < 8 or caixa[3] - caixa[1] < 8:
            descartes["caixa_minuscula"] += 1
            continue
        tamanhos.append((h, w))
        lado_les = max(caixa[2] - caixa[0], caixa[3] - caixa[1])
        cabe = bool(lado_les * 1.25 <= S / esc_ctx)   # a janela padrão do treino não precisa crescer
        # contexto: mesma normalização do CBIS (percentis do tecido na mamografia inteira)
        img_ctx = N.normalizar_mamografia(g)
        tela_c, _f, lado, cx_tela = N.janela_contexto(img_ctx, tuple(int(round(v)) for v in caixa), S, esc_ctx)
        # recorte: percentis do próprio recorte (como o DICOM de recorte do CBIS) + tela com a escala física equivalente
        a, b, c, d = recorte_com_margem(g, caixa, args.margem_recorte)
        rec = percentis_para_u8(g[a:c, b:d])
        tela_r, _fr = nucleo.montar_tela(rec, S, esc_rec)
        Xr.append(tela_r)
        Xc.append(tela_c)
        caixas_tela.append(cx_tela)
        meta.append((chave, rot, rec.shape[0] * rec.shape[1], len(caixas), str(caminho), aviso, y_ach_i, cabe))

    n = len(meta)
    if not n:
        raise SystemExit(f"❌ Nenhuma lesão montada. Descartes: {dict(descartes)}")
    base = {
        "ok": np.ones(n, dtype=bool),
        "y_pat": np.array([m[1] for m in meta]),
        "y_ach": np.array([m[6] for m in meta]),          # 0 massa | 1 calcificação | -100 os dois/desconhecido
        "pac": np.array([m[0][0] for m in meta]),
        "caminhos": np.array([m[4] for m in meta]),
        "area": np.array([m[2] for m in meta], dtype=np.float64),
        "fator": np.zeros(n, dtype=np.float32),
        "n_regioes": np.array([m[3] for m in meta]),
        "cabe_janela": np.array([m[7] for m in meta]),
    }
    saida = Path(args.saida)
    sufixo = f"{int(args.pitch_um)}um"
    np.savez_compressed(saida / f"cddcesm_recorte_{sufixo}.npz", X=np.stack(Xr), **base)
    np.savez_compressed(saida / f"cddcesm_contexto_{sufixo}.npz", X=np.stack(Xc), **base)
    with open(saida / "cddcesm_resumo.csv", "w", newline="", encoding="utf-8") as f:
        w_ = csv.writer(f)
        w_.writerow(["paciente", "lado_vista", "y_pat", "area_recorte_px", "n_regioes", "arquivo"])
        for m in meta:
            w_.writerow([m[0][0], f"{m[0][1]}_{m[0][2]}", m[1], m[2], m[3], m[4]])

    y = base["y_pat"]
    ya = base["y_ach"]
    print(f"   achados: massa {int((ya == 0).sum())} | calcificação {int((ya == 1).sum())} | massa+calcificação/indef. {int((ya == -100).sum())}")
    print(f"\n✅ {n} lesões (uma por imagem DM) | pacientes {len(set(base['pac'].tolist()))} | "
          f"malignas {int(y.sum())} ({y.mean() * 100:.1f}%) | baseline benigno {(1 - y.mean()) * 100:.1f}%")
    th = np.array(tamanhos)
    print(f"   tamanho das imagens (altura x largura): mediana {int(np.median(th[:, 0]))} x {int(np.median(th[:, 1]))} | "
          f"mín {int(th[:, 0].min())} x {int(th[:, 1].min())} | máx {int(th[:, 0].max())} x {int(th[:, 1].max())}")
    cj = base["cabe_janela"]
    print(f"   lesões que cabem na janela padrão do treino: {int(cj.sum())} de {n} "
          f"(malignas {int(y[cj].sum())}) | maiores que a janela: {int((~cj).sum())}")
    print(f"   imagens com mais de uma região: {int((base['n_regioes'] > 1).sum())} (usada: {args.regiao})")
    if descartes:
        print(f"   descartadas: {dict(descartes)}")
    print(f"💾 {saida / f'cddcesm_recorte_{sufixo}.npz'}\n💾 {saida / f'cddcesm_contexto_{sufixo}.npz'}")
    # prancha de conferência: contexto (esq.) e recorte (dir.) de 12 lesões sorteadas
    rng = np.random.default_rng(0)
    escolhidas = rng.choice(n, size=min(12, n), replace=False)
    lado = 256
    from PIL import ImageDraw
    prancha = Image.new("RGB", (lado * 4, lado * 3), (0, 0, 0))
    for j, i in enumerate(escolhidas):
        for k, X in enumerate((Xc, Xr)):
            im = Image.fromarray(X[i]).resize((lado, lado)).convert("RGB")
            if k == 0:   # contexto: caixa vermelha = onde a lesão deveria estar
                f_ = lado / float(S)
                y0, x0, y1, x1 = [v * f_ for v in caixas_tela[i]]
                ImageDraw.Draw(im).rectangle([x0, y0, x1, y1], outline=(255, 40, 40), width=2)
            prancha.paste(im, (((j % 2) * 2 + k) * lado, (j // 2) * lado))
    prancha.save(saida / f"cddcesm_conferencia_{sufixo}.png")
    print(f"🖼️  {saida / f'cddcesm_conferencia_{sufixo}.png'}  (cada par: contexto com a caixa em vermelho | recorte). CONFIRA: a caixa deve cercar uma lesão.")


if __name__ == "__main__":
    main()
