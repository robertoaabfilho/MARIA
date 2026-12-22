"""
================================================================================
 DIAGNÓSTICO "OUT-OF-FOLD" — onde o modelo MARIA acerta e erra (SEM usar o teste)
================================================================================
Usa os 5 modelos do K-fold (kfold_resultados/modelo_dobra_*.pth) e prevê, para
cada imagem do pool de TREINO, usando apenas o modelo que NUNCA viu aquele
paciente (predição "out-of-fold"). Como o teste oficial não participa, dá para
usar o resultado para DECIDIR melhorias sem contaminar a avaliação final.

Reproduz exatamente as mesmas dobras do treinar_kfold.py (mesma lista de
exemplos, mesma chave de paciente P_xxxxx, mesmo GroupKFold).

Mostra:
  - acurácia, AUC, sensibilidade e especificidade (o que a acurácia esconde)
  - o mesmo separado por tipo de achado (massa x calcificação)
  - acurácia por tamanho do recorte (pixels originais do DICOM)
  - melhor limiar de decisão (em vez de 0,5 fixo)
Salva também oof_predicoes.csv com uma linha por imagem.

Como rodar (a partir da pasta do projeto, ex.: ~/MARIA/MARIA.3):
    source ~/tcia_env/bin/activate
    python3 diagnostico_oof.py
================================================================================
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader

PASTA_SCRIPT = Path(__file__).resolve().parent
PASTA_MODELO = PASTA_SCRIPT / "modelo"
if PASTA_MODELO.is_dir() and str(PASTA_MODELO) not in sys.path:
    sys.path.insert(0, str(PASTA_MODELO))


# -----------------------------------------------------------------------------
# Métricas (separadas do resto para poderem ser testadas sem GPU nem DICOM)
# -----------------------------------------------------------------------------

def metricas_binarias(y_true, p_maligno, limiar=0.5):
    """Acurácia, AUC, sensibilidade, especificidade e matriz de confusão."""
    y_true = np.asarray(y_true)
    p = np.asarray(p_maligno)
    pred = (p >= limiar).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    n = len(y_true)
    auc = roc_auc_score(y_true, p) if len(set(y_true.tolist())) == 2 else float("nan")
    return {
        "n": n,
        "acc": (tp + tn) / n if n else float("nan"),
        "auc": auc,
        "sens": tp / (tp + fn) if (tp + fn) else float("nan"),
        "espec": tn / (tn + fp) if (tn + fp) else float("nan"),
        "baseline": max(int((y_true == 1).sum()), int((y_true == 0).sum())) / n if n else float("nan"),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def melhor_limiar_youden(y_true, p_maligno):
    """Limiar que maximiza sensibilidade + especificidade - 1 (índice de Youden)."""
    y_true = np.asarray(y_true)
    p = np.asarray(p_maligno)
    melhor, melhor_j = 0.5, -1.0
    for t in np.unique(np.round(p, 3)):
        m = metricas_binarias(y_true, p, limiar=float(t))
        j = (m["sens"] if m["sens"] == m["sens"] else 0) + (m["espec"] if m["espec"] == m["espec"] else 0) - 1
        if j > melhor_j:
            melhor_j, melhor = j, float(t)
    return melhor, melhor_j


def formatar(nome, m):
    return (
        f"   {nome:<22} n={m['n']:<5} acc={m['acc']*100:5.1f}%  AUC={m['auc']:.3f}  "
        f"sens={m['sens']*100:5.1f}%  espec={m['espec']*100:5.1f}%  (baseline={m['baseline']*100:.1f}%)"
    )


def tamanho_original(caminho):
    """Linhas x colunas do DICOM, lendo só o cabeçalho (rápido)."""
    import pydicom
    ds = pydicom.dcmread(caminho, stop_before_pixels=True)
    return int(getattr(ds, "Rows", 0)), int(getattr(ds, "Columns", 0))


# -----------------------------------------------------------------------------
# Principal
# -----------------------------------------------------------------------------

def main():
    from treinar_maria_cbis_ddsm import (
        CFG, montar_lista_arquivos, criar_transformacoes, DatasetCBISDDSM, MultiTaskResNet50,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--modo_serie", choices=["completa", "recorte"], default="recorte")
    parser.add_argument("--pasta_modelos", default=str(PASTA_SCRIPT / "kfold_resultados"))
    parser.add_argument("--saida_csv", default=str(PASTA_SCRIPT / "oof_predicoes.csv"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Dispositivo: {device}")

    exemplos = montar_lista_arquivos(CFG.raiz_base, CFG.subsets_treino, CFG.pastas_patologia, args.modo_serie)
    print(f"📂 {len(exemplos)} imagens do pool de treino (teste oficial NÃO é usado).")
    grupos = [e[3] for e in exemplos]  # número real do paciente (P_xxxxx)

    gkf = GroupKFold(n_splits=args.n_folds)
    linhas = []

    for dobra, (_idx_tr, idx_val) in enumerate(gkf.split(list(range(len(exemplos))), groups=grupos), start=1):
        caminho_modelo = Path(args.pasta_modelos) / f"modelo_dobra_{dobra}.pth"
        if not caminho_modelo.exists():
            raise SystemExit(f"❌ Modelo da dobra {dobra} não encontrado: {caminho_modelo}")

        modelo = MultiTaskResNet50(pesos_imagenet=False, dropout=0.0).to(device)
        modelo.load_state_dict(torch.load(caminho_modelo, map_location=device))
        modelo.eval()

        exs = [exemplos[i] for i in idx_val]
        loader = DataLoader(
            DatasetCBISDDSM(exs, criar_transformacoes(treino=False)),
            batch_size=CFG.batch_size, shuffle=False, num_workers=CFG.num_workers,
        )
        probs = []
        with torch.no_grad():
            for imagens, _rp, _ra in loader:
                saida_pat, _ = modelo(imagens.to(device))
                probs.extend(F.softmax(saida_pat, dim=1)[:, 1].cpu().tolist())

        for (caminho, rot_pat, rot_ach, paciente), p in zip(exs, probs):
            try:
                linhas_px, colunas_px = tamanho_original(caminho)
            except Exception:
                linhas_px, colunas_px = 0, 0
            linhas.append({
                "dobra": dobra, "paciente": paciente, "caminho": caminho,
                "y_patologia": rot_pat, "y_achado": rot_ach,
                "p_maligno": p, "altura_px": linhas_px, "largura_px": colunas_px,
                "area_px": linhas_px * colunas_px,
            })
        print(f"   dobra {dobra}: {len(exs)} imagens previstas")

    with open(args.saida_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        w.writeheader()
        w.writerows(linhas)
    print(f"💾 Predições salvas em {args.saida_csv}")

    y = np.array([l["y_patologia"] for l in linhas])
    p = np.array([l["p_maligno"] for l in linhas])
    ach = np.array([l["y_achado"] for l in linhas])
    area = np.array([l["area_px"] for l in linhas])

    print("\n" + "=" * 86)
    print("📊 DIAGNÓSTICO OUT-OF-FOLD (limiar 0,5) — patologia")
    print("=" * 86)
    print(formatar("TODAS", metricas_binarias(y, p)))
    print(formatar("Massas", metricas_binarias(y[ach == 0], p[ach == 0])))
    print(formatar("Calcificações", metricas_binarias(y[ach == 1], p[ach == 1])))

    print("\n   Por dobra:")
    for d in sorted(set(l["dobra"] for l in linhas)):
        m = np.array([l["dobra"] == d for l in linhas])
        print(formatar(f"dobra {d}", metricas_binarias(y[m], p[m])))

    validos = area > 0
    if validos.sum() > 30:
        cortes = np.quantile(area[validos], [1 / 3, 2 / 3])
        faixas = [
            ("recorte pequeno", validos & (area <= cortes[0])),
            ("recorte médio", validos & (area > cortes[0]) & (area <= cortes[1])),
            ("recorte grande", validos & (area > cortes[1])),
        ]
        print("\n   Por tamanho do recorte original (tercis da área em pixels):")
        for nome, m in faixas:
            print(formatar(nome, metricas_binarias(y[m], p[m])))
        print(f"   (cortes de área: {cortes[0]:.0f} px² e {cortes[1]:.0f} px²; "
              f"mediana de lado ≈ {np.sqrt(np.median(area[validos])):.0f} px — a rede recebe 224 px)")

    limiar, j = melhor_limiar_youden(y, p)
    print(f"\n   Melhor limiar (Youden) nas predições out-of-fold: {limiar:.3f} (J={j:.3f})")
    print(formatar("com esse limiar", metricas_binarias(y, p, limiar)))
    print("   (limiar ajustado nas mesmas predições -> levemente otimista; serve para diagnosticar, não para reportar)")

    print("\n" + "=" * 86)
    print("Como ler:")
    print("  - AUC perto de 0,5 = sem poder de discriminação; 0,7-0,8 = moderado; >0,85 = bom.")
    print("  - Se 'baseline' ~ 'acc', o modelo quase não supera chutar sempre a classe mais comum.")
    print("  - Diferença grande massa x calcificação indica que vale tratá-las separadamente.")
    print("  - Acurácia caindo com o tamanho do recorte indica perda de detalhe na redução para 224 px.")
    print("=" * 86)


if __name__ == "__main__":
    main()
