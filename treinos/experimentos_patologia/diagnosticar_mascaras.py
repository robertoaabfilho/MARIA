#!/usr/bin/env python3
"""
Diagnóstico das lesões 'sem_mascara' do gerar_contexto: por que a máscara da lesão não é encontrada?

    python3 diagnosticar_mascaras.py --conjunto teste 2>&1 | tee diagnostico_mascaras.log

Reaproveita a MESMA varredura do gerar_contexto e classifica cada lesão que falha em:
  A) nenhum arquivo da lesão com PatientID reconhecível (a máscara pode ter outro formato de PatientID)
  B) há arquivos da lesão, mas nenhum com o MESMO tamanho (linhas x colunas) da mamografia completa
  C) há arquivo com o mesmo tamanho, mas não é binário (não parece máscara)
  D) outro motivo
e mostra exemplos concretos (formas, descrições, PatientIDs).
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pydicom

PASTA = Path(__file__).resolve().parent
for cand in (PASTA / "modelo", PASTA):
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

import maria_contexto_nucleo as N  # noqa: E402
from treinar_maria_cbis_ddsm import CFG, escolher_arquivo_da_serie  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conjunto", choices=["treino", "teste"], default="teste")
    ap.add_argument("--exemplos", type=int, default=4)
    args = ap.parse_args()
    subsets = CFG.subsets_treino if args.conjunto == "treino" else CFG.subsets_teste
    print(f"📂 Varrendo {CFG.raiz_base} ({', '.join(subsets)}) ...")
    alvos, completas, candidatos = N.varrer(CFG.raiz_base, subsets, CFG.pastas_patologia, escolher_arquivo_da_serie)

    classes, exemplos = Counter(), {}
    for a in alvos:
        p = N.parse_pid(a["pid"])
        if p is None or p[4] is None:
            continue
        grupo, pac, lado, vista, lesao = p
        fulls = completas.get((grupo, pac, lado, vista), [])
        if not fulls:
            classes["sem_completa"] += 1
            continue
        full = max(fulls, key=lambda r: r["rows"] * r["cols"])
        cands = candidatos.get((grupo, pac, lado, vista, lesao), [])
        masc, motivo = N.achar_mascara(cands, full, a["caminho"])
        if masc is not None:
            classes["ok"] += 1
            continue
        outros = [c for c in cands if c["caminho"] != a["caminho"]]
        if not outros:
            cls = "A_sem_outro_arquivo_da_lesao"
        elif not any((c["rows"], c["cols"]) == (full["rows"], full["cols"]) for c in outros):
            cls = "B_tamanho_diferente_da_completa"
        else:
            cls = "C_mesmo_tamanho_mas_nao_binario"
        classes[f"{grupo.split('-')[0]}:{cls}"] += 1
        chave = f"{grupo.split('-')[0]}:{cls}"
        if len(exemplos.setdefault(chave, [])) < args.exemplos:
            exemplos[chave].append((a, full, outros))

    print("\nResumo (grupo:classe):")
    for k, v in sorted(classes.items()):
        print(f"   {k:<48}{v:>5}")
    for chave, lista in exemplos.items():
        print(f"\n=== EXEMPLOS {chave} ===")
        for a, full, outros in lista:
            print(f"  lesão {a['pid']}")
            print(f"    completa: {Path(full['caminho']).parent.name[-12:]}/{Path(full['caminho']).name} "
                  f"linhas x colunas = {full['rows']} x {full['cols']}")
            print(f"    recorte : {Path(a['caminho']).parent.name[-12:]}/{Path(a['caminho']).name}")
            if not outros:
                # lista TUDO que há na pasta da série, mesmo com PatientID fora do padrão
                pasta = Path(a["caminho"]).parent
                for f in sorted(pasta.glob("*.dcm")):
                    try:
                        ds = pydicom.dcmread(str(f), stop_before_pixels=True)
                        print(f"    na pasta: {f.name} | PatientID={getattr(ds, 'PatientID', None)} | "
                              f"desc={getattr(ds, 'SeriesDescription', None)} | {getattr(ds, 'Rows', '?')} x {getattr(ds, 'Columns', '?')}")
                    except Exception as e:
                        print(f"    na pasta: {f.name} (ilegível: {e})")
            for c in outros[:4]:
                try:
                    arr = pydicom.dcmread(c["caminho"]).pixel_array
                    bin_ = N.eh_binaria(arr)
                    u = len(np.unique(arr))
                except Exception:
                    bin_, u = "?", "?"
                print(f"    outro   : {Path(c['caminho']).name} | desc={c['desc']} | {c['rows']} x {c['cols']} | "
                      f"valores únicos={u} | binário={bin_}")


if __name__ == "__main__":
    main()
