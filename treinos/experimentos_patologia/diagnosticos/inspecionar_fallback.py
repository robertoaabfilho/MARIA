"""
================================================================================
 INSPEÇÃO DAS IMAGENS ESCOLHIDAS POR "FALLBACK" (sem descrição de recorte)
================================================================================
No modo "recorte", o script de treino escolhe o arquivo cuja SeriesDescription
contém "crop". Se nenhum arquivo da pasta tiver descrição útil, cai no
"fallback": pega o de MAIOR resolução. No log do teste oficial apareceram 246
dessas escolhas (no pool de treino: 0). Se o arquivo de maior resolução for uma
máscara ou uma mamografia inteira, o teste está recebendo imagens que NÃO são
recortes de lesão.

Este script NÃO usa modelo nenhum: só descreve o que foi escolhido, em treino e
teste: descrição, dimensões, e se a imagem parece binária (máscara).

Como rodar (na pasta do projeto):
    python3 inspecionar_fallback.py 2>&1 | tee inspecionar_fallback.log
================================================================================
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

PASTA = Path(__file__).resolve().parent
if (PASTA / "modelo").is_dir():
    sys.path.insert(0, str(PASTA / "modelo"))

LADO_IMAGEM_INTEIRA = 2000  # lado (px) a partir do qual a imagem parece uma mamografia completa


def parece_binaria(arr, limite=3):
    """True se a imagem tem no máximo `limite` valores distintos (típico de máscara)."""
    return len(np.unique(arr)) <= limite


def classificar_tipo(lado, binaria):
    if binaria:
        return "binária (parece MÁSCARA)"
    if lado >= LADO_IMAGEM_INTEIRA:
        return "grande, não binária (parece MAMOGRAFIA INTEIRA)"
    return "pequena, não binária (parece RECORTE)"


def descrever_arquivo(caminho):
    import pydicom
    ds = pydicom.dcmread(str(caminho), stop_before_pixels=True)
    linhas, colunas = int(getattr(ds, "Rows", 0)), int(getattr(ds, "Columns", 0))
    return {
        "arquivo": Path(caminho).name,
        "descricao": str(getattr(ds, "SeriesDescription", "")) or "(vazia)",
        "linhas": linhas, "colunas": colunas,
        "lado": float(np.sqrt(linhas * colunas)),
    }


def varrer(subsets, pastas_patologia, raiz, escolher):
    fallbacks, total = [], 0
    for subset in subsets:
        pasta_subset = Path(raiz) / subset
        if not pasta_subset.exists():
            continue
        for nome_pat in pastas_patologia:
            pasta_pat = pasta_subset / nome_pat
            if not pasta_pat.exists():
                continue
            for pasta_serie in pasta_pat.iterdir():
                if not pasta_serie.is_dir():
                    continue
                caminho, classif, _ = escolher(pasta_serie, "recorte")
                if caminho is None:
                    continue
                total += 1
                if classif == "fallback_maior_area":
                    fallbacks.append((pasta_serie, caminho))
    return fallbacks, total


def resumir(nome, fallbacks, total):
    import pydicom
    print("=" * 96)
    print(f"{nome}: {len(fallbacks)} fallbacks em {total} séries com imagem escolhida")
    if not fallbacks:
        return []
    tipos, descricoes, exemplos = Counter(), Counter(), []
    for pasta, caminho in fallbacks:
        info = descrever_arquivo(caminho)
        try:
            binaria = parece_binaria(pydicom.dcmread(str(caminho)).pixel_array)
        except Exception:
            binaria = False
        tipo = classificar_tipo(info["lado"], binaria)
        tipos[tipo] += 1
        descricoes[info["descricao"]] += 1
        exemplos.append((pasta, caminho, info, tipo))
    print("   Tipo provável da imagem escolhida:")
    for t, n in tipos.most_common():
        print(f"     {n:>5}  {t}")
    print("   Descrições (SeriesDescription) mais comuns nos fallbacks:")
    for d, n in descricoes.most_common(6):
        print(f"     {n:>5}  {d}")
    return exemplos


def main():
    from treinar_maria_cbis_ddsm import CFG, escolher_arquivo_da_serie

    for nome, subsets in (("POOL DE TREINO", CFG.subsets_treino), ("TESTE OFICIAL", CFG.subsets_teste)):
        fb, total = varrer(subsets, CFG.pastas_patologia, CFG.raiz_base, escolher_arquivo_da_serie)
        exemplos = resumir(nome, fb, total)
        if nome == "TESTE OFICIAL" and exemplos:
            print("\n   Exemplos (5 primeiras pastas): TODOS os arquivos da pasta e o que foi escolhido")
            import pydicom
            for pasta, caminho, info, tipo in exemplos[:5]:
                print(f"   - {pasta.parent.parent.name}/{pasta.parent.name}/{pasta.name}")
                for arq in sorted(pasta.iterdir()):
                    if not arq.is_file():
                        continue
                    try:
                        d = descrever_arquivo(arq)
                        marca = "  <== ESCOLHIDO" if arq == caminho else ""
                        print(f"       {d['arquivo']:<14} desc={d['descricao'][:38]:<38} {d['linhas']}x{d['colunas']}{marca}")
                    except Exception as e:
                        print(f"       {arq.name}: erro {e}")
    print("=" * 96)
    print("Como ler:")
    print("  - Muitos 'MAMOGRAFIA INTEIRA' ou 'MÁSCARA' entre os fallbacks do teste = o teste está recebendo")
    print("    imagens que não são recortes; os números do teste de recorte ficam contaminados.")
    print("  - 'RECORTE' = a descrição só estava vazia/diferente, e a escolha está correta.")


if __name__ == "__main__":
    main()
