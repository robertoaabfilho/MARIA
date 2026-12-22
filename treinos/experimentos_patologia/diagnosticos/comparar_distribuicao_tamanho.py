"""
================================================================================
 COMPARAÇÃO DA DISTRIBUIÇÃO DE TAMANHO: pool de treino x teste oficial
================================================================================
Não usa NENHUM modelo: só descreve os dados (tamanho do recorte em pixels e
proporção de malignos por faixa de tamanho). Serve para entender por que o K-fold
(74%) fica acima do teste oficial (64-68%): se o teste tiver outra mistura de
tamanhos ou outra relação tamanho x malignidade, parte do gap é mudança de
distribuição, e não falha do modelo.

Uso descritivo apenas: NÃO use este resultado para ajustar o modelo ao teste.

Como rodar (na pasta do projeto):
    python3 comparar_distribuicao_tamanho.py
================================================================================
"""
import sys
from pathlib import Path

import numpy as np

PASTA = Path(__file__).resolve().parent
if (PASTA / "modelo").is_dir():
    sys.path.insert(0, str(PASTA / "modelo"))


def area_px(caminho):
    import pydicom
    ds = pydicom.dcmread(caminho, stop_before_pixels=True)
    return int(getattr(ds, "Rows", 0)) * int(getattr(ds, "Columns", 0))


def coletar(exemplos):
    y, a, ach = [], [], []
    for caminho, rot_pat, rot_ach, _pid in exemplos:
        try:
            ar = area_px(caminho)
        except Exception:
            continue
        if ar > 0:
            y.append(rot_pat); a.append(ar); ach.append(rot_ach)
    return np.array(y), np.array(a, dtype=float), np.array(ach)


def main():
    from treinar_maria_cbis_ddsm import CFG, montar_lista_arquivos

    treino = montar_lista_arquivos(CFG.raiz_base, CFG.subsets_treino, CFG.pastas_patologia, "recorte")
    teste = montar_lista_arquivos(CFG.raiz_base, CFG.subsets_teste, CFG.pastas_patologia, "recorte")
    y_tr, a_tr, ach_tr = coletar(treino)
    y_te, a_te, ach_te = coletar(teste)

    print("=" * 92)
    print(f"{'':<22}{'pool de treino':>20}{'teste oficial':>20}")
    print(f"{'imagens':<22}{len(y_tr):>20}{len(y_te):>20}")
    print(f"{'% maligno':<22}{y_tr.mean()*100:>19.1f}%{y_te.mean()*100:>19.1f}%")
    print(f"{'% calcificação':<22}{ach_tr.mean()*100:>19.1f}%{ach_te.mean()*100:>19.1f}%")
    print(f"{'lado mediano (px)':<22}{np.sqrt(np.median(a_tr)):>20.0f}{np.sqrt(np.median(a_te)):>20.0f}")
    print("=" * 92)

    cortes = np.quantile(a_tr, np.linspace(0, 1, 6))
    cortes[0], cortes[-1] = 0, np.inf
    print("Faixas de tamanho definidas pelos QUINTIS DO POOL DE TREINO:")
    print(f"{'faixa':<8}{'lado~px':>9}{'% das imgs (treino)':>22}{'% das imgs (teste)':>20}"
          f"{'%maligno (treino)':>19}{'%maligno (teste)':>18}")
    for i in range(5):
        m_tr = (a_tr >= cortes[i]) & (a_tr < cortes[i + 1])
        m_te = (a_te >= cortes[i]) & (a_te < cortes[i + 1])
        lado = np.sqrt(np.median(a_tr[m_tr])) if m_tr.any() else float("nan")
        pm_tr = y_tr[m_tr].mean() * 100 if m_tr.any() else float("nan")
        pm_te = y_te[m_te].mean() * 100 if m_te.any() else float("nan")
        print(f"{i+1:<8}{lado:>9.0f}{m_tr.mean()*100:>21.1f}%{m_te.mean()*100:>19.1f}%"
              f"{pm_tr:>18.1f}%{pm_te:>17.1f}%")
    print("=" * 92)
    print("Como ler:")
    print("  - '% das imgs' muito diferente entre treino e teste = mistura de tamanhos diferente.")
    print("  - '%maligno' por faixa diferente = a relação tamanho x malignidade não é a mesma no teste.")
    print("  - Se as duas colunas forem parecidas, o gap vem de outra coisa (aparelho, população, rótulo).")


if __name__ == "__main__":
    main()
