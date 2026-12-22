"""
Recortes de lesão do CDD-CESM (mamografia DIGITAL, baixa energia) para o TREINO da patologia, no mesmo formato
do cache do CBIS-DDSM (tela 512 px, uint8) e com a MESMA preparação que o maria.py usa na hora de classificar:
caixa do contorno + 20 px na resolução original -> maria.entrada_patologia (percentis 1-99, escala fixa, centralizado).

Rótulos: a patologia do CDD-CESM é da IMAGEM. Uma imagem maligna com mais de uma lesão contornada não diz qual delas
é maligna -> só a MAIOR entra (como maligna); as demais ficam de fora. Imagens benignas: todas as lesões são benignas. Tipo de achado: massa (0) se
a imagem aparece só na aba de massas, calcificação (1) se só na de calcificações; senão desconhecido (-100, ignorado).
Saída: dados/cdd_recortes_512.npz (X, y_pat, y_ach, pac, caminhos, area, ok, fator)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

H = Path.home()
sys.path.insert(0, str(H / "MARIA/MARIA/modelo"))
sys.argv = sys.argv[:1]
import maria as M  # noqa: E402

AQUI = Path(__file__).resolve().parent
XLSX = H / "MARIA/dados/cdd_cesm/Radiology-manual-annotations.xlsx"


def main():
    a = pd.read_csv(H / "MARIA/dados/preparados/deteccao/anotacoes_cdd.csv").dropna(subset=["x0"])
    a = a[a.patologia.isin(["BENIGN", "MALIGNANT"])]
    n_reg = a.groupby("chave").size()
    a["n_regioes"] = a.chave.map(n_reg)
    # imagem maligna com várias regiões: só a MAIOR entra (como maligna; é a lesão principal na grande maioria),
    # as demais ficam de fora (não se sabe se são benignas). Mesma convenção da validação externa no CDD-CESM.
    a["area_caixa"] = (a.x1 - a.x0) * (a.y1 - a.y0)
    maior = a.groupby("chave")["area_caixa"].transform("max") == a["area_caixa"]
    amb = (a.patologia == "MALIGNANT") & (a.n_regioes > 1) & ~maior
    print(f"lesões contornadas: {len(a)} | excluídas (regiões menores de imagens malignas com várias lesões): "
          f"{int(amb.sum())}")
    a = a[~amb].drop_duplicates(["chave", "area_caixa"])
    abas = pd.read_excel(XLSX, sheet_name=None)
    nomes = lambda aba: set("CDD_" + abas[aba].Image_name.astype(str).str.strip())  # noqa: E731
    massa, calc = nomes("mass_description"), nomes("calcifications")
    arquivos = {p.stem: p for p in (H / "MARIA/dados/cdd_cesm").rglob("*_DM_*.jpg")}
    X, y_pat, y_ach, pac, cam, area = [], [], [], [], [], []
    for r in a.itertuples():
        arq = arquivos.get(r.chave[4:])
        if arq is None:
            continue
        img = np.asarray(Image.open(arq).convert("L")).astype(np.float32)
        f = r.largura_orig / r.largura
        Hh, W = img.shape
        x0, y0, x1, y1 = [int(v * f) for v in (r.x0, r.y0, r.x1, r.y1)]
        m = M.MARGEM_RECORTE
        rec = img[max(0, y0 - m):min(Hh, y1 + m), max(0, x0 - m):min(W, x1 + m)]
        if min(rec.shape) < 16:
            continue
        X.append(M.entrada_patologia(rec))
        y_pat.append(int(r.patologia == "MALIGNANT"))
        y_ach.append(0 if r.chave in massa and r.chave not in calc else 1 if r.chave in calc and r.chave not in massa else -100)
        pac.append(f"CDD{int(r.paciente_cdd)}")
        cam.append(f"{arq}#{r.lesao}")
        area.append(float(rec.shape[0] * rec.shape[1]))
    n = len(X)
    saida = AQUI / "dados"
    saida.mkdir(exist_ok=True)
    np.savez_compressed(saida / "cdd_recortes_512.npz", X=np.stack(X), y_pat=np.array(y_pat), y_ach=np.array(y_ach),
                        pac=np.array(pac), caminhos=np.array(cam), area=np.array(area), ok=np.ones(n, bool),
                        fator=np.ones(n, np.float32))
    ya = np.array(y_ach)
    print(f"✅ {n} recortes de {len(set(pac))} pacientes | malignos {sum(y_pat)} | massa {int((ya == 0).sum())}, "
          f"calcificação {int((ya == 1).sum())}, achado desconhecido {int((ya < 0).sum())}")


if __name__ == "__main__":
    main()
