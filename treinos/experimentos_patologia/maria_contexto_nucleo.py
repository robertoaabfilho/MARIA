"""
================================================================================
 MARIA — RECORTE COM CONTEXTO (sem PyTorch): mamografia completa + máscara da lesão
================================================================================
O recorte "apertado" do CBIS-DDSM (arquivo "cropped images") mostra só a lesão. Aqui montamos, para a
MESMA lesão, uma janela da mamografia completa centrada na lesão, com tecido ao redor (contexto):

  1) acha, para cada recorte, a mamografia completa do mesmo paciente+lado+vista e a máscara (ROI) da lesão;
  2) a máscara é o arquivo binário com o MESMO tamanho da mamografia completa (no CBIS-DDSM a máscara e o
     recorte às vezes vêm trocados de série; por isso identificamos pelo formato, não pelo nome);
  3) corta uma janela quadrada centrada na caixa da máscara, com escala FIXA (padrão 0,30, a mesma ordem de
     grandeza do pré-treino do Mammo-CLIP: mamografia inteira ~1500 px de altura); se a lesão for maior que a
     janela, a janela cresce o necessário (a lesão sempre cabe com folga);
  4) normaliza pelos percentis 1-99 do tecido da mamografia INTEIRA (a mesma intensidade para todas as janelas
     da mesma mama).

A máscara só serve para dizer ONDE está a lesão; ela não contém o rótulo. Em uso real é preciso informar onde
está a lesão (caixa/ponto), como já acontece com o recorte.
================================================================================
"""
import re
from pathlib import Path

import numpy as np
import pydicom
from PIL import Image

import maria_v2_nucleo as nucleo

REGEX_PID = re.compile(r"(Mass|Calc)-(Training|Test)_P_(\d+)_(LEFT|RIGHT)_(CC|MLO)(?:_(\d+))?")
# Formato alternativo (aparece no Calc-Test): 'P_00466_LEFT_MLO_1.dcm' — SEM o grupo 'Calc-Test' e com '.dcm' no fim.
REGEX_PID_SEM_GRUPO = re.compile(r"^P_(\d+)_(LEFT|RIGHT)_(CC|MLO)(?:_(\d+))?(?:\.dcm)?$")


def parse_pid(pid, grupo_padrao=None):
    """'Mass-Training_P_00001_LEFT_CC_1' -> ('Mass-Training', 'P_00001', 'LEFT', 'CC', '1'); sem lesão -> None no fim.
    Se o PatientID vier sem o grupo ('P_00466_LEFT_MLO_1.dcm'), usa grupo_padrao (o nome do subset onde o arquivo está)."""
    m = REGEX_PID.search(str(pid))
    if m:
        return (f"{m.group(1)}-{m.group(2)}", f"P_{m.group(3)}", m.group(4), m.group(5), m.group(6))
    if grupo_padrao:
        m = REGEX_PID_SEM_GRUPO.match(str(pid).strip())
        if m:
            return (grupo_padrao, f"P_{m.group(1)}", m.group(2), m.group(3), m.group(4))
    return None


# -----------------------------------------------------------------------------
# Varredura das pastas
# -----------------------------------------------------------------------------

def varrer(raiz_base, subsets, pastas_patologia, escolher):
    """Percorre as séries e devolve (alvos, completas, candidatos).
      alvos      : lista de dict (um por recorte "de verdade"): caminho, pid, y_pat, y_ach, area_crop
      completas  : {(grupo, paciente, lado, vista): [registro, ...]}   (PatientID SEM número de lesão)
      candidatos : {(grupo, paciente, lado, vista, lesao): [registro, ...]}  (qualquer arquivo daquela lesão)
    registro = {caminho, desc, rows, cols}"""
    raiz = Path(raiz_base)
    alvos, completas, candidatos = [], {}, {}
    for subset in subsets:
        pasta_subset = raiz / subset
        if not pasta_subset.exists():
            continue
        y_ach = 1 if subset.startswith("Calc") else 0
        for nome_pat, y_pat in pastas_patologia.items():
            pasta_pat = pasta_subset / nome_pat
            if not pasta_pat.exists():
                continue
            for serie in sorted(pasta_pat.iterdir()):
                if not serie.is_dir():
                    continue
                caminho, classe, pid = escolher(serie, "recorte")
                if caminho is not None and classe == "bateu_modo":
                    try:
                        ds = pydicom.dcmread(str(caminho), stop_before_pixels=True)
                        area = int(ds.Rows) * int(ds.Columns)
                    except Exception:
                        area = 0
                    alvos.append({"caminho": str(caminho), "pid": pid, "y_pat": y_pat, "y_ach": y_ach, "area_crop": area})
                for f in sorted(serie.rglob("*.dcm")):
                    try:
                        ds = pydicom.dcmread(str(f), stop_before_pixels=True)
                    except Exception:
                        continue
                    p = parse_pid(getattr(ds, "PatientID", ""), grupo_padrao=subset)
                    if p is None:
                        continue
                    reg = {"caminho": str(f), "desc": str(getattr(ds, "SeriesDescription", "")).lower(),
                           "rows": int(getattr(ds, "Rows", 0)), "cols": int(getattr(ds, "Columns", 0))}
                    grupo, pac, lado, vista, lesao = p
                    if lesao is None:
                        completas.setdefault((grupo, pac, lado, vista), []).append(reg)
                    else:
                        candidatos.setdefault((grupo, pac, lado, vista, lesao), []).append(reg)
    return alvos, completas, candidatos


# -----------------------------------------------------------------------------
# Imagem e máscara
# -----------------------------------------------------------------------------

def ler_dicom_float(caminho):
    ds = pydicom.dcmread(str(caminho))
    arr = ds.pixel_array
    try:
        arr = nucleo.apply_voi_lut(arr, ds)
    except Exception:
        pass
    arr = arr.astype(np.float32)
    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        arr = arr.max() - arr
    return arr


def normalizar_mamografia(arr, p_baixo=1.0, p_alto=99.0):
    """float -> uint8 (0-255) com percentis do TECIDO (ignora o fundo escuro) da mamografia inteira."""
    mn, mx = float(arr.min()), float(arr.max())
    if mx <= mn:
        return np.zeros(arr.shape, dtype=np.uint8)
    tecido = arr > (mn + 0.05 * (mx - mn))
    amostra = arr[tecido] if tecido.sum() > 1000 else arr.ravel()
    lo, hi = np.percentile(amostra, [p_baixo, p_alto])
    if hi <= lo:
        lo, hi = mn, mx
    out = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    out[~tecido] = 0.0                      # fundo = preto
    return (out * 255.0).astype(np.uint8)


def eh_binaria(arr):
    u = np.unique(arr)
    return 1 < len(u) <= 3 and (arr > 0).mean() < 0.5


def achar_mascara(candidatos_lesao, completa, caminho_recorte):
    """Devolve (mascara_bool, motivo). Procura o arquivo binário com o formato da mamografia completa."""
    shape_full = (completa["rows"], completa["cols"])
    cands = [c for c in candidatos_lesao if c["caminho"] != caminho_recorte]
    for c in cands:
        if (c["rows"], c["cols"]) == shape_full:
            try:
                arr = pydicom.dcmread(c["caminho"]).pixel_array
            except Exception:
                continue
            if eh_binaria(arr):
                return arr > 0, "ok"
    # plano B: máscara com formato diferente, mas mesma proporção -> redimensiona (vizinho mais próximo)
    for c in cands:
        if "mask" in c["desc"] and c["rows"] and c["cols"]:
            if abs(c["rows"] / c["cols"] - shape_full[0] / shape_full[1]) < 0.03 * shape_full[0] / shape_full[1]:
                try:
                    arr = pydicom.dcmread(c["caminho"]).pixel_array
                except Exception:
                    continue
                if eh_binaria(arr):
                    img = Image.fromarray((arr > 0).astype(np.uint8) * 255).resize((shape_full[1], shape_full[0]), Image.NEAREST)
                    return np.asarray(img) > 0, "redimensionada"
    return None, "sem_mascara"


def caixa_da_mascara(mascara):
    linhas = np.where(mascara.any(axis=1))[0]
    colunas = np.where(mascara.any(axis=0))[0]
    if len(linhas) == 0:
        return None
    return int(linhas[0]), int(colunas[0]), int(linhas[-1]) + 1, int(colunas[-1]) + 1   # y0, x0, y1, x1


def janela_contexto(img_u8, caixa, tamanho=512, escala=0.30, folga=1.25):
    """Janela quadrada centrada na caixa da lesão. Lado em pixels originais = tamanho/escala (cresce se a lesão
    não couber com folga). Devolve (tela uint8 tamanho x tamanho, fator aplicado, lado, caixa na tela)."""
    y0, x0, y1, x1 = caixa
    cy, cx = (y0 + y1) / 2.0, (x0 + x1) / 2.0
    lado = tamanho / escala
    maior = max(y1 - y0, x1 - x0) * folga
    if maior > lado:
        lado = maior
    lado = int(round(lado))
    wy0, wx0 = int(round(cy - lado / 2.0)), int(round(cx - lado / 2.0))
    canvas = np.zeros((lado, lado), dtype=np.uint8)
    H, W = img_u8.shape
    sy0, sx0 = max(0, wy0), max(0, wx0)
    sy1, sx1 = min(H, wy0 + lado), min(W, wx0 + lado)
    if sy1 > sy0 and sx1 > sx0:
        canvas[sy0 - wy0:sy1 - wy0, sx0 - wx0:sx1 - wx0] = img_u8[sy0:sy1, sx0:sx1]
    fator = tamanho / float(lado)
    tela = np.asarray(Image.fromarray(canvas).resize((tamanho, tamanho), Image.LANCZOS if fator < 1 else Image.BICUBIC))
    caixa_tela = ((y0 - wy0) * fator, (x0 - wx0) * fator, (y1 - wy0) * fator, (x1 - wx0) * fator)
    return tela, fator, lado, caixa_tela


# -----------------------------------------------------------------------------
# Montagem do conjunto
# -----------------------------------------------------------------------------

def montar_conjunto(alvos, completas, candidatos, numero_paciente_real, tamanho=512, escala=0.30,
                    progresso=lambda x, **k: x, limite=None, ocultar_lesao=False):
    """Devolve (dados, falhas). dados segue o mesmo esquema do cache do treinar_patologia_v2."""
    por_full, falhas, ok_info = {}, [], []
    for a in alvos[:limite] if limite else alvos:
        p = parse_pid(a["pid"])
        if p is None or p[4] is None:
            falhas.append((a["caminho"], "pid_invalido"))
            continue
        grupo, pac, lado, vista, lesao = p
        fulls = completas.get((grupo, pac, lado, vista), [])
        if not fulls:
            falhas.append((a["caminho"], "sem_completa"))
            continue
        full = max(fulls, key=lambda r: r["rows"] * r["cols"])
        por_full.setdefault(full["caminho"], []).append((a, full, candidatos.get((grupo, pac, lado, vista, lesao), []), pac))

    X, meta = [], []
    for caminho_full, itens in progresso(list(por_full.items()), desc="Mamografias"):
        try:
            img = normalizar_mamografia(ler_dicom_float(caminho_full))
        except Exception as e:
            falhas.extend((a["caminho"], f"erro_leitura_completa:{e}") for a, *_ in itens)
            continue
        for a, full, cands, pac in itens:
            masc, motivo = achar_mascara(cands, full, a["caminho"])
            if masc is None:
                falhas.append((a["caminho"], motivo))
                continue
            caixa = caixa_da_mascara(masc)
            if caixa is None:
                falhas.append((a["caminho"], "mascara_vazia"))
                continue
            tela, fator, lado, caixa_tela = janela_contexto(img, caixa, tamanho, escala)
            if ocultar_lesao:   # TESTE DE ATALHO: apaga a lesão (caixa + 5% de folga) e deixa só o entorno
                cy0, cx0, cy1, cx1 = caixa_tela
                m_y, m_x = 0.05 * (cy1 - cy0), 0.05 * (cx1 - cx0)
                tela = tela.copy()
                tela[max(0, int(cy0 - m_y)):min(tamanho, int(np.ceil(cy1 + m_y))),
                     max(0, int(cx0 - m_x)):min(tamanho, int(np.ceil(cx1 + m_x)))] = 0
            X.append(tela)
            meta.append((a, numero_paciente_real(a["pid"]), fator, lado, caixa, caixa_tela, motivo))

    n = len(X)
    dados = {
        "X": np.stack(X) if n else np.zeros((0, tamanho, tamanho), np.uint8),
        "area": np.array([m[0]["area_crop"] for m in meta], dtype=np.float64),
        "fator": np.array([m[2] for m in meta], dtype=np.float32),
        "ok": np.ones(n, dtype=bool),
        "y_pat": np.array([m[0]["y_pat"] for m in meta]),
        "y_ach": np.array([m[0]["y_ach"] for m in meta]),
        "pac": np.array([m[1] for m in meta]),
        "caminhos": np.array([m[0]["caminho"] for m in meta]),   # = caminho do recorte (chave p/ comparar com os OOF)
        "lado_px": np.array([m[3] for m in meta]),
        "caixa": np.array([m[4] for m in meta]),
        "caixa_tela": np.array([m[5] for m in meta], dtype=np.float32),
        "mascara_redimensionada": np.array([m[6] == "redimensionada" for m in meta]),
    }
    return dados, falhas
