#!/usr/bin/env python3
"""
Gera o conjunto de RECORTES (lesão recortada, sem contexto) do CBIS-DDSM, no mesmo formato do cache do
treinar_patologia_v2.py, para usar como --treino_extra (ex.: partição de TESTE oficial no treino final).

    python3 gerar_recortes.py --conjunto teste            # recortes_teste_512_1.00.npz  (~3 min)

Mesmo pré-processamento do treino do Mammo-CLIP 512 (percentis 1-99 + tela 512, escala 1,0, sem fallback).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

PASTA = Path(__file__).resolve().parent
for cand in (PASTA / "modelo", PASTA):
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

import maria_v2_nucleo as nucleo  # noqa: E402
import treinar_patologia_v2 as v2  # noqa: E402
from treinar_maria_cbis_ddsm import CFG, escolher_arquivo_da_serie, numero_paciente_real  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conjunto", choices=["treino", "teste"], default="teste")
    ap.add_argument("--tamanho", type=int, default=512)
    ap.add_argument("--escala", type=float, default=1.0)
    args = ap.parse_args()

    subsets = CFG.subsets_treino if args.conjunto == "treino" else CFG.subsets_teste
    lista, desc = nucleo.listar_recortes(CFG.raiz_base, subsets, CFG.pastas_patologia,
                                         escolher_arquivo_da_serie, numero_paciente_real, False)
    print(f"📂 {args.conjunto}: {len(lista)} recortes (descartadas {desc} séries por fallback).")
    saida = PASTA / f"recortes_{args.conjunto}_{args.tamanho}_{args.escala:.2f}.npz"
    cache = PASTA / f"_cache_recortes_{args.conjunto}_{args.tamanho}.npz"
    dados = v2.construir_dados(lista, args.tamanho, args.escala, cache)
    d = v2.filtrar(dados, dados["ok"])
    np.savez_compressed(saida, **d)
    n = len(d["y_pat"])
    print(f"✅ {n} recortes | malignos {int(d['y_pat'].sum())} ({d['y_pat'].mean() * 100:.1f}%) | "
          f"pacientes {len(set(d['pac'].tolist()))}\n💾 {saida}")


if __name__ == "__main__":
    main()
