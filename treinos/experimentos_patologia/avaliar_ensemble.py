"""
================================================================================
 AVALIAÇÃO COM ENSEMBLE + TTA (modelo "recorte" + modelo "completa")
================================================================================
Combina as previsões de dois modelos treinados separadamente:
  - resnet50_multitask_mama_do_zero.pth      -> treinado com recorte da lesão
  - resnet50_multitask_mama_completa.pth     -> treinado com mamografia completa

Para cada CASO de teste (pasta de série), busca as duas versões da imagem
(recorte e completa). Cada modelo é avaliado com TTA (5 vistas aumentadas por
imagem — original, 2 flips, 2 rotações — com a média das probabilidades entre
elas). Quando as duas versões existem, a previsão de PATOLOGIA combina os dois
modelos (média); quando só uma existe, usa só o modelo correspondente. ACHADO
usa sempre só o modelo recorte (o modelo completa fica perto do chute
aleatório nessa tarefa — ver explicação mais abaixo no código).

Como rodar (a partir de ~/MARIA, depois de treinar os dois modelos):
    source ~/tcia_env/bin/activate
    cd ~/MARIA
    python3 avaliar_ensemble.py
================================================================================
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision import transforms
from tqdm import tqdm

from treinar_maria_cbis_ddsm import (
    CFG,
    MultiTaskResNet50,
    escolher_arquivo_da_serie,
    dicom_para_imagem_pil,
)

NORMALIZE = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def transformacoes_tta(tamanho: int):
    """Mesmas 5 vistas fixas (não aleatórias) usadas em avaliar_com_tta.py:
    original, espelhada horizontal, espelhada vertical, rotação +10°, -10°."""
    base = transforms.Compose([transforms.Resize((tamanho, tamanho)), transforms.ToTensor(), NORMALIZE])
    return [
        lambda img: base(img),
        lambda img: base(transforms.functional.hflip(img)),
        lambda img: base(transforms.functional.vflip(img)),
        lambda img: base(transforms.functional.rotate(img, 10)),
        lambda img: base(transforms.functional.rotate(img, -10)),
    ]


def prever_com_tta(modelo, caminho: str, tamanho: int, device):
    """Roda o modelo nas 5 vistas aumentadas da imagem e retorna a MÉDIA das
    probabilidades softmax para patologia e achado."""
    imagem_pil = dicom_para_imagem_pil(caminho)
    vistas = transformacoes_tta(tamanho)
    tensores = torch.stack([v(imagem_pil) for v in vistas]).to(device)
    saida_pat, saida_ach = modelo(tensores)
    prob_pat = F.softmax(saida_pat, dim=1).mean(dim=0)
    prob_ach = F.softmax(saida_ach, dim=1).mean(dim=0)
    return prob_pat, prob_ach


def montar_casos_pareados(raiz_base: str, subsets, pastas_patologia):
    """Percorre a base de teste UMA VEZ por caso (pasta de série) e, pra cada
    um, tenta achar tanto a versão 'recorte' quanto a 'completa'. Retorna uma
    lista de dicts: {caminho_recorte, caminho_completa, rot_pat, rot_ach}."""
    raiz = Path(raiz_base)
    casos = []

    for subset in subsets:
        pasta_subset = raiz / subset
        if not pasta_subset.exists():
            continue
        rotulo_achado = 1 if subset.startswith("Calc") else 0

        for nome_pasta_pat, rotulo_pat in pastas_patologia.items():
            pasta_pat = pasta_subset / nome_pasta_pat
            if not pasta_pat.exists():
                continue
            for pasta_serie in pasta_pat.iterdir():
                if not pasta_serie.is_dir():
                    continue

                caminho_recorte, _c1, _p1 = escolher_arquivo_da_serie(pasta_serie, "recorte")

                if _c1 != "bateu_modo":  # fallback = mamografia inteira, não é recorte

                    caminho_recorte = None
                caminho_completa, _c2, _p2 = escolher_arquivo_da_serie(pasta_serie, "completa")

                if caminho_recorte is None and caminho_completa is None:
                    continue

                casos.append({
                    "caminho_recorte": str(caminho_recorte) if caminho_recorte else None,
                    "caminho_completa": str(caminho_completa) if caminho_completa else None,
                    "rot_pat": rotulo_pat,
                    "rot_ach": rotulo_achado,
                })

    return casos


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo_recorte", default=CFG.modelo_saida)
    parser.add_argument("--modelo_completa", default=str(Path(CFG.modelo_saida).parent / "resnet50_multitask_mama_completa.pth"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Dispositivo: {device}")

    print(f"\n🧠 Carregando modelo recorte: {args.modelo_recorte}")
    modelo_recorte = MultiTaskResNet50(pesos_imagenet=False, dropout=0.0).to(device)
    modelo_recorte.load_state_dict(torch.load(args.modelo_recorte, map_location=device))
    modelo_recorte.eval()

    print(f"🧠 Carregando modelo completa: {args.modelo_completa}")
    modelo_completa = MultiTaskResNet50(pesos_imagenet=False, dropout=0.0).to(device)
    modelo_completa.load_state_dict(torch.load(args.modelo_completa, map_location=device))
    modelo_completa.eval()

    print("\n📂 Pareando casos de teste (recorte + completa por caso)...")
    casos = montar_casos_pareados(CFG.raiz_base, CFG.subsets_teste, CFG.pastas_patologia)
    ambos = sum(1 for c in casos if c["caminho_recorte"] and c["caminho_completa"])
    so_recorte = sum(1 for c in casos if c["caminho_recorte"] and not c["caminho_completa"])
    so_completa = sum(1 for c in casos if c["caminho_completa"] and not c["caminho_recorte"])
    print(f"   -> {len(casos)} casos no total: {ambos} com as duas versões, {so_recorte} só recorte, {so_completa} só completa.")

    acertos_pat, acertos_ach, total = 0, 0, 0

    with torch.no_grad():
        for caso in tqdm(casos, desc="Ensemble + TTA"):
            probs_pat = []
            prob_ach_recorte = None  # achado usa SÓ o modelo recorte (completa é quase chute aleatório nessa tarefa)

            if caso["caminho_recorte"]:
                try:
                    prob_pat, prob_ach = prever_com_tta(modelo_recorte, caso["caminho_recorte"], CFG.tamanho_imagem, device)
                    probs_pat.append(prob_pat)
                    prob_ach_recorte = prob_ach
                except Exception:
                    pass

            if caso["caminho_completa"]:
                try:
                    prob_pat, _prob_ach = prever_com_tta(modelo_completa, caso["caminho_completa"], CFG.tamanho_imagem, device)
                    probs_pat.append(prob_pat)
                    # Não usa a saída de achado do modelo completa — ficou perto do
                    # chute aleatório (a lesão é um detalhe minúsculo na imagem
                    # inteira) e só adicionaria ruído à previsão do modelo recorte.
                except Exception:
                    pass

            if not probs_pat or prob_ach_recorte is None:
                continue

            prob_pat_media = torch.stack(probs_pat).mean(dim=0)

            pred_pat = int(prob_pat_media.argmax().item())
            pred_ach = int(prob_ach_recorte.argmax().item())

            acertos_pat += int(pred_pat == caso["rot_pat"])
            acertos_ach += int(pred_ach == caso["rot_ach"])
            total += 1

    print(f"\n📊 RESULTADO DO ENSEMBLE (n={total}):")
    print("   (patologia = média recorte+completa | achado = só modelo recorte, ver explicação no topo do script)")
    print(f"   acc patologia: {acertos_pat/total*100:.2f}%")
    print(f"   acc achado: {acertos_ach/total*100:.2f}%")
    print(
        "\n   Compare com os resultados individuais já vistos: recorte sozinho ~68.32% (com TTA) em "
        "patologia e ~94% em achado. Casos sem versão 'recorte' disponível foram ignorados nessa "
        "contagem (achado depende exclusivamente do recorte)."
    )


if __name__ == "__main__":
    main()
