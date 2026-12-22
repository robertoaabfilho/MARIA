#!/usr/bin/env python3
"""
Monta uma PASTA DE EXEMPLOS ALEATÓRIOS dos dois conjuntos (CBIS-DDSM e CDD-CESM), pronta para o maria_v3.py,
e um gabarito (rótulo verdadeiro) para conferir depois.

    python3 preparar_exemplos.py --n_cbis 10 --n_cdd 10 \
        --cdd_imagens cdd_cesm/imagens \
        --cdd_segmentacoes cdd_cesm/Radiology_hand_drawn_segmentations_v2.csv \
        --cdd_anotacoes cdd_cesm/Radiology-manual-annotations.xlsx

Saída (pasta exemplos_cbis_cdd/):
    <caso>_recorte_cc.png | <caso>_recorte_mlo.png   um recorte por caso (o que o maria_v3 usa)
    <caso>_completa.png                              só com --com_completa (mamografia inteira)
    gabarito.csv                                     amostra, fonte, rotulo_real, achado, arquivo
    LEIAME.txt

Depois:
    python3 maria_v3.py --pasta exemplos_cbis_cdd
    python3 conferir_exemplos.py            # compara results_v3.csv com o gabarito

ATENÇÃO:
  - Os exemplos do CBIS-DDSM foram vistos no TREINO pelos modelos finais (treino e teste oficiais): servem para
    DEMONSTRAÇÃO, não para medir desempenho. Os do CDD-CESM nunca foram vistos.
  - CDD-CESM: o recorte vem da caixa da segmentação + 15% de margem, ampliado por pitch/50 (--pitch_um) para ficar
    na mesma escala física do CBIS-DDSM (o maria_v3 usa escala 1,0 em PNG). É o mesmo pré-processamento da
    validação externa. O pitch do JPEG é uma suposição (70 ou 100 µm).
  - Por padrão os exemplos são balanceados (metade malignos, metade benignos) por fonte.
"""
import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PASTA = Path(__file__).resolve().parent
for cand in (PASTA / "modelo", PASTA):
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

import maria_contexto_nucleo as N  # noqa: E402  (parse_pid, sem torch)
import maria_v2_nucleo as nucleo  # noqa: E402  (ler_dicom_cinza, montar_tela)
import preparar_cddcesm as C  # noqa: E402  (leitura do CDD-CESM)

NOME_ROTULO = {0: "Benigno", 1: "Maligno"}


def balanceado(itens, n, rng):
    """Sorteia n itens (dict com 'y_pat') com metade de cada classe, quando possível."""
    pos = [i for i in itens if i["y_pat"] == 1]
    neg = [i for i in itens if i["y_pat"] == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    k1 = min(len(pos), n // 2 + n % 2)
    k0 = min(len(neg), n - k1)
    k1 = min(len(pos), n - k0)
    return pos[:k1] + neg[:k0]


# -----------------------------------------------------------------------------
# CBIS-DDSM
# -----------------------------------------------------------------------------

def candidatos_cbis(conjuntos):
    from treinar_maria_cbis_ddsm import CFG, escolher_arquivo_da_serie
    subsets = {"treino": CFG.subsets_treino, "teste": CFG.subsets_teste, "ambos": CFG.subsets_treino + CFG.subsets_teste}[conjuntos]
    raiz = Path(CFG.raiz_base)
    saida = []
    for subset in subsets:
        for nome_pat, y_pat in CFG.pastas_patologia.items():
            pasta_pat = raiz / subset / nome_pat
            if not pasta_pat.exists():
                continue
            for serie in pasta_pat.iterdir():
                if not serie.is_dir():
                    continue
                caminho, classe, pid = escolher_arquivo_da_serie(serie, "recorte")
                if caminho is None or classe != "bateu_modo":
                    continue
                p = N.parse_pid(pid)
                if p is None or p[4] is None:
                    continue
                grupo, pac, lado, vista, lesao = p
                saida.append({"caminho": str(caminho), "y_pat": y_pat, "achado": "Calcificação" if subset.startswith("Calc") else "Massa",
                              "caso": f"CBIS_{grupo}_{pac}_{lado}_{lesao}_{nome_pat}", "vista": vista, "fonte": f"CBIS-{grupo}"})
    return saida


def exportar_cbis(item, pasta, com_completa):
    img = nucleo.ler_dicom_cinza(item["caminho"])
    sufixo = {"CC": "recorte_cc", "MLO": "recorte_mlo"}.get(item["vista"], "recorte")
    arq = pasta / f"{item['caso']}_{sufixo}.png"
    Image.fromarray(img).save(arq)
    return arq


# -----------------------------------------------------------------------------
# CDD-CESM
# -----------------------------------------------------------------------------

def candidatos_cdd(args):
    seg = C.carregar_segmentacoes(C.ler_tabela(args.cdd_segmentacoes))
    anot = C.ler_tabela(args.cdd_anotacoes)
    rot = C.carregar_rotulos(anot)
    ach = C.carregar_achados(anot)
    idx = C.indexar_imagens(args.cdd_imagens)
    esc_rec = args.pitch_um / C.PITCH_CBIS_UM
    esc_ctx = C.ESCALA_CONTEXTO_CBIS * args.pitch_um / C.PITCH_CBIS_UM
    saida = []
    for chave, info in sorted(seg.items()):
        r = rot.get(chave, info["rotulo_seg"])
        caminho = idx.get((chave, "DM"))
        caixas = info["por_tipo"].get("DM")
        if r is None or caminho is None or not caixas:
            continue
        massa, calc = C.classificar_achado(ach.get(chave, ""))
        if not (massa or calc):
            continue
        if args.cdd_regiao_unica and len(caixas) != 1:
            continue
        saida.append({"caminho": str(caminho), "y_pat": int(r), "caixa": caixas[0], "chave": chave,
                      "achado": "Calcificação" if (calc and not massa) else ("Massa" if (massa and not calc) else "Massa+Calcificação"),
                      "caso": f"CDD_{chave[0]}_{chave[1]}_{chave[2]}_{'MALIGNANT' if r else 'BENIGN'}", "vista": chave[2], "fonte": "CDD-CESM",
                      "esc_rec": esc_rec, "esc_ctx": esc_ctx})
    return saida


def exportar_cdd(item, pasta, margem, com_completa):
    g = C.ler_cinza(item["caminho"])
    h, w = g.shape
    y0, x0, y1, x1 = item["caixa"]
    caixa = (max(0, y0), max(0, x0), min(h, y1), min(w, x1))
    a, b, c, d = C.recorte_com_margem(g, caixa, margem)
    rec = Image.fromarray(C.percentis_para_u8(g[a:c, b:d]))
    f = item["esc_rec"]
    if abs(f - 1.0) > 1e-6:   # mesma escala física do CBIS-DDSM (o maria_v3 usa escala 1,0 em PNG)
        rec = rec.resize((max(1, round(rec.width * f)), max(1, round(rec.height * f))), Image.BICUBIC if f > 1 else Image.LANCZOS)
    sufixo = {"CC": "recorte_cc", "MLO": "recorte_mlo"}.get(item["vista"], "recorte")
    arq = pasta / f"{item['caso']}_{sufixo}.png"
    rec.save(arq)
    if com_completa:
        Image.fromarray(C.percentis_para_u8(g)).save(pasta / f"{item['caso']}_completa.png")
    return arq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_cbis", type=int, default=10)
    ap.add_argument("--n_cdd", type=int, default=10)
    ap.add_argument("--cbis_conjunto", choices=["treino", "teste", "ambos"], default="ambos")
    ap.add_argument("--cdd_imagens", default=None)
    ap.add_argument("--cdd_segmentacoes", default=None)
    ap.add_argument("--cdd_anotacoes", default=None)
    ap.add_argument("--pitch_um", type=float, default=100.0)
    ap.add_argument("--cdd_regiao_unica", action=argparse.BooleanOptionalAction, default=True,
                    help="só imagens do CDD-CESM com UMA região segmentada (rótulo sem ambiguidade); padrão: sim")
    ap.add_argument("--margem_recorte", type=float, default=0.15)
    ap.add_argument("--com_completa", action="store_true", help="exporta também a mamografia completa (CDD-CESM)")
    ap.add_argument("--aleatorio", action="store_true", help="NÃO balancear benigno/maligno (sorteio puro)")
    ap.add_argument("--semente", type=int, default=7)
    ap.add_argument("--pasta_saida", default=str(PASTA / "exemplos_cbis_cdd"))
    args = ap.parse_args()

    rng = random.Random(args.semente)
    pasta = Path(args.pasta_saida).expanduser()
    pasta.mkdir(parents=True, exist_ok=True)
    gabarito = []

    def sortear(itens, n):
        if args.aleatorio:
            itens = list(itens)
            rng.shuffle(itens)
            return itens[:n]
        return balanceado(itens, n, rng)

    if args.n_cbis > 0:
        print(f"📂 CBIS-DDSM ({args.cbis_conjunto}): listando lesões ...")
        cand = candidatos_cbis(args.cbis_conjunto)
        print(f"   {len(cand)} lesões disponíveis")
        for it in sortear(cand, args.n_cbis):
            arq = exportar_cbis(it, pasta, args.com_completa)
            gabarito.append((it["caso"], it["fonte"], NOME_ROTULO[it["y_pat"]], it["achado"], arq.name))
    if args.n_cdd > 0:
        if not (args.cdd_imagens and args.cdd_segmentacoes and args.cdd_anotacoes):
            raise SystemExit("❌ Para o CDD-CESM informe --cdd_imagens, --cdd_segmentacoes e --cdd_anotacoes (ou use --n_cdd 0).")
        print("📂 CDD-CESM: listando lesões ...")
        cand = candidatos_cdd(args)
        print(f"   {len(cand)} lesões disponíveis (massa/calcificação{', região única' if args.cdd_regiao_unica else ''})")
        for it in sortear(cand, args.n_cdd):
            arq = exportar_cdd(it, pasta, args.margem_recorte, args.com_completa)
            gabarito.append((it["caso"], it["fonte"], NOME_ROTULO[it["y_pat"]], it["achado"], arq.name))

    if not gabarito:
        raise SystemExit("❌ Nenhum exemplo foi gerado.")
    with open(pasta / "gabarito.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["amostra", "fonte", "rotulo_real", "achado_real", "arquivo"])
        w.writerows(gabarito)
    (pasta / "LEIAME.txt").write_text(
        "Exemplos aleatórios do CBIS-DDSM e do CDD-CESM, prontos para: python3 maria_v3.py --pasta <esta pasta>\n"
        "gabarito.csv traz o rótulo verdadeiro; o maria_v3 NÃO o usa (só os PNG).\n"
        "- CBIS-DDSM: os modelos finais viram essas lesões no treino -> demonstração, não medida de desempenho.\n"
        f"- CDD-CESM: recorte da caixa da segmentação (+{args.margem_recorte * 100:.0f}% de margem), ampliado x{args.pitch_um / C.PITCH_CBIS_UM:.2f} "
        f"(pixel suposto de {args.pitch_um:.0f} µm). Nunca visto no treino.\n"
        "- O limiar 0,5 foi calibrado no CBIS-DDSM; no CDD-CESM a sensibilidade/especificidade se deslocam.\n",
        encoding="utf-8")
    cont = {}
    for g in gabarito:
        cont[(g[1].split("-")[0], g[2])] = cont.get((g[1].split("-")[0], g[2]), 0) + 1
    print(f"\n✅ {len(gabarito)} exemplos em {pasta}")
    for (fonte, rot), n in sorted(cont.items()):
        print(f"   {fonte:<6}{rot:<10}{n}")
    print(f"\nPróximo passo:\n   python3 maria_v3.py --pasta {pasta}\n   python3 conferir_exemplos.py")


if __name__ == "__main__":
    main()
