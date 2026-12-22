"""
Gera o conjunto de RECORTES COM CONTEXTO (janela da mamografia completa centrada na lesão) a partir do
CBIS-DDSM já organizado. Veja maria_contexto_nucleo.py para a explicação.

    python3 gerar_contexto.py --conjunto treino          # ~15-30 min
    python3 gerar_contexto.py --conjunto teste           # só se for usar o teste (não é necessário agora)

Saídas:
  contexto_<conjunto>_<tamanho>_<escala>.npz     (mesmo esquema do cache do v2; 'caminhos' = caminho do recorte)
  contexto_<conjunto>_falhas.csv                 (lesões sem mamografia completa/máscara, e o motivo)
  contexto_previews/                             (janelas de exemplo com a caixa da lesão, para CONFERIR A OLHO)
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm

PASTA = Path(__file__).resolve().parent
for cand in (PASTA / "modelo", PASTA):
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

import maria_contexto_nucleo as N  # noqa: E402
from treinar_maria_cbis_ddsm import CFG, escolher_arquivo_da_serie, numero_paciente_real  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conjunto", choices=["treino", "teste"], default="treino")
    ap.add_argument("--tamanho", type=int, default=512)
    ap.add_argument("--escala", type=float, default=0.30, help="fator pixel original -> pixel de saída (0,30 ≈ Mammo-CLIP)")
    ap.add_argument("--previews", type=int, default=16)
    ap.add_argument("--limite", type=int, default=None, help="(teste rápido) só as N primeiras lesões")
    ap.add_argument("--ocultar_lesao", action="store_true",
                    help="TESTE DE ATALHO: apaga a lesão da janela (só o entorno). Se o modelo ainda acertar, ele usa atalhos")
    args = ap.parse_args()

    subsets = CFG.subsets_treino if args.conjunto == "treino" else CFG.subsets_teste
    print(f"📂 Varrendo {CFG.raiz_base} ({args.conjunto}: {', '.join(subsets)}) ...")
    alvos, completas, candidatos = N.varrer(CFG.raiz_base, subsets, CFG.pastas_patologia, escolher_arquivo_da_serie)
    print(f"   {len(alvos)} recortes reais | {len(completas)} mamografias completas | {len(candidatos)} lesões com arquivos")

    dados, falhas = N.montar_conjunto(alvos, completas, candidatos, numero_paciente_real,
                                      args.tamanho, args.escala, progresso=tqdm, limite=args.limite,
                                      ocultar_lesao=args.ocultar_lesao)
    n = len(dados["y_pat"])
    print(f"\n✅ {n} de {len(alvos)} lesões com contexto ({n / max(1, len(alvos)) * 100:.1f}%).")
    if n:
        print(f"   máscaras redimensionadas: {int(dados['mascara_redimensionada'].sum())}")
        lado = dados["lado_px"]
        print(f"   janela em px originais: mediana {int(np.median(lado))} | mín {lado.min()} | máx {lado.max()} "
              f"(lesões maiores que a janela padrão {int(args.tamanho / args.escala)} px: {(lado > args.tamanho / args.escala + 1).sum()})")
        print(f"   malignos: {int(dados['y_pat'].sum())} de {n} ({dados['y_pat'].mean() * 100:.1f}%)")
    if falhas:
        print("\n⚠️  Lesões que ficaram de fora:")
        for motivo, c in Counter(m.split(":")[0] for _c, m in falhas).most_common():
            print(f"   {motivo:<28} {c}")
        with open(PASTA / f"contexto_{args.conjunto}_falhas.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["caminho_recorte", "motivo"])
            w.writerows(falhas)

    saida = PASTA / f"contexto_{args.conjunto}_{args.tamanho}_{args.escala:.2f}{'_semlesao' if args.ocultar_lesao else ''}.npz"
    np.savez_compressed(saida, **dados)
    print(f"\n💾 {saida}")

    if args.previews and n:
        pasta_prev = PASTA / ("contexto_previews_semlesao" if args.ocultar_lesao else "contexto_previews")
        pasta_prev.mkdir(exist_ok=True)
        rng = np.random.default_rng(0)
        for i in rng.choice(n, size=min(args.previews, n), replace=False):
            im = Image.fromarray(dados["X"][i]).convert("RGB")
            y0, x0, y1, x1 = dados["caixa_tela"][i]
            ImageDraw.Draw(im).rectangle([x0, y0, x1, y1], outline=(255, 0, 0), width=2)
            rotulo = "maligno" if dados["y_pat"][i] == 1 else "benigno"
            im.save(pasta_prev / f"{i:04d}_{rotulo}_{dados['pac'][i]}.png")
        print(f"🖼️  Exemplos em {pasta_prev}/ — ABRA e confira que a caixa vermelha está sobre a lesão.")


if __name__ == "__main__":
    main()
