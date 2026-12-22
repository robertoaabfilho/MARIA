"""
================================================================================
 ENSEMBLE TRIPLO: recorte + completa + multivista (CC+MLO)
================================================================================
Combina os três modelos treinados neste projeto, por LESÃO (não por imagem
solta), usando o PatientID do DICOM pra saber quais arquivos pertencem à
mesma lesão:

  - PATOLOGIA: média das previsões de recorte (TTA, média das vistas
    disponíveis), completa (TTA, média das vistas disponíveis) e multivista
    (quando a lesão tem as duas vistas CC+MLO em recorte).
  - ACHADO: média de recorte e multivista (completa fica de fora — ficou
    perto do chute aleatório nessa tarefa nos testes anteriores).

Como rodar (a partir de ~/MARIA, com os três modelos já treinados):
    source ~/tcia_env/bin/activate
    cd ~/MARIA
    python3 avaliar_ensemble_triplo.py
================================================================================
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision import transforms
from tqdm import tqdm

from treinar_maria_cbis_ddsm import CFG, MultiTaskResNet50, dicom_para_imagem_pil, escolher_arquivo_da_serie
from treinar_maria_multivista import MultiViewResNet50, parse_patient_id

NORMALIZE = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def transformacoes_tta(tamanho: int):
    base = transforms.Compose([transforms.Resize((tamanho, tamanho)), transforms.ToTensor(), NORMALIZE])
    return [
        lambda img: base(img),
        lambda img: base(transforms.functional.hflip(img)),
        lambda img: base(transforms.functional.vflip(img)),
        lambda img: base(transforms.functional.rotate(img, 10)),
        lambda img: base(transforms.functional.rotate(img, -10)),
    ]


def prever_com_tta(modelo, caminho: str, tamanho: int, device):
    imagem_pil = dicom_para_imagem_pil(caminho)
    vistas = transformacoes_tta(tamanho)
    tensores = torch.stack([v(imagem_pil) for v in vistas]).to(device)
    saida_pat, saida_ach = modelo(tensores)
    prob_pat = F.softmax(saida_pat, dim=1).mean(dim=0)
    prob_ach = F.softmax(saida_ach, dim=1).mean(dim=0)
    return prob_pat, prob_ach


# Agrupamento por lesão em 2 passadas (a completa não tem nº de lesão): versão corrigida
from avaliar_pipeline_final import montar_grupos_lesao  # noqa: E402



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo_recorte", default=CFG.modelo_saida)
    parser.add_argument("--modelo_completa", default=str(Path(CFG.modelo_saida).parent / "resnet50_multitask_mama_completa.pth"))
    parser.add_argument("--modelo_multivista", default=str(Path(CFG.modelo_saida).parent / "resnet50_multivista.pth"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Dispositivo: {device}")

    print("\n🧠 Carregando os três modelos...")
    modelo_recorte = MultiTaskResNet50(pesos_imagenet=False, dropout=0.0).to(device)
    modelo_recorte.load_state_dict(torch.load(args.modelo_recorte, map_location=device))
    modelo_recorte.eval()

    modelo_completa = MultiTaskResNet50(pesos_imagenet=False, dropout=0.0).to(device)
    modelo_completa.load_state_dict(torch.load(args.modelo_completa, map_location=device))
    modelo_completa.eval()

    modelo_multivista = MultiViewResNet50(pesos_imagenet=False, dropout=0.0).to(device)
    modelo_multivista.load_state_dict(torch.load(args.modelo_multivista, map_location=device))
    modelo_multivista.eval()

    print("\n📂 Agrupando o conjunto de teste por lesão (CC/MLO x recorte/completa)...")
    grupos = montar_grupos_lesao(CFG.raiz_base, CFG.subsets_teste, CFG.pastas_patologia)
    print(f"   -> {len(grupos)} lesões de teste encontradas.")

    transformacao_simples = transforms.Compose(
        [transforms.Resize((CFG.tamanho_imagem, CFG.tamanho_imagem)), transforms.ToTensor(), NORMALIZE]
    )

    acertos_pat, acertos_ach, total = 0, 0, 0

    with torch.no_grad():
        for chave_lesao, dados in tqdm(grupos.items(), desc="Ensemble triplo"):
            vistas = dados["vistas"]
            probs_pat_fontes = []
            probs_ach_fontes = []

            # ---- Modelo recorte (TTA, média das vistas disponíveis) ----
            recorte_probs_pat, recorte_probs_ach = [], []
            for vista, caminhos in vistas.items():
                if "recorte" in caminhos:
                    try:
                        prob_pat, prob_ach = prever_com_tta(modelo_recorte, caminhos["recorte"], CFG.tamanho_imagem, device)
                        recorte_probs_pat.append(prob_pat)
                        recorte_probs_ach.append(prob_ach)
                    except Exception:
                        pass
            if recorte_probs_pat:
                probs_pat_fontes.append(torch.stack(recorte_probs_pat).mean(dim=0))
                probs_ach_fontes.append(torch.stack(recorte_probs_ach).mean(dim=0))

            # ---- Modelo completa (TTA, média das vistas disponíveis) — só patologia ----
            completa_probs_pat = []
            for vista, caminhos in vistas.items():
                if "completa" in caminhos:
                    try:
                        prob_pat, _prob_ach = prever_com_tta(modelo_completa, caminhos["completa"], CFG.tamanho_imagem, device)
                        completa_probs_pat.append(prob_pat)
                    except Exception:
                        pass
            if completa_probs_pat:
                probs_pat_fontes.append(torch.stack(completa_probs_pat).mean(dim=0))

            # ---- Modelo multivista (só quando as duas vistas de recorte existem) ----
            if "CC" in vistas and "MLO" in vistas and "recorte" in vistas["CC"] and "recorte" in vistas["MLO"]:
                try:
                    img_cc = dicom_para_imagem_pil(vistas["CC"]["recorte"])
                    img_mlo = dicom_para_imagem_pil(vistas["MLO"]["recorte"])
                    tensor_cc = transformacao_simples(img_cc).unsqueeze(0).to(device)
                    tensor_mlo = transformacao_simples(img_mlo).unsqueeze(0).to(device)
                    saida_pat, saida_ach = modelo_multivista(tensor_cc, tensor_mlo)
                    probs_pat_fontes.append(F.softmax(saida_pat, dim=1)[0])
                    probs_ach_fontes.append(F.softmax(saida_ach, dim=1)[0])
                except Exception:
                    pass

            if not probs_pat_fontes or not probs_ach_fontes:
                continue

            prob_pat_final = torch.stack(probs_pat_fontes).mean(dim=0)
            prob_ach_final = torch.stack(probs_ach_fontes).mean(dim=0)

            pred_pat = int(prob_pat_final.argmax().item())
            pred_ach = int(prob_ach_final.argmax().item())

            acertos_pat += int(pred_pat == dados["rot_pat"])
            acertos_ach += int(pred_ach == dados["rot_ach"])
            total += 1

    print(f"\n📊 RESULTADO DO ENSEMBLE TRIPLO (n={total} lesões):")
    print(f"   acc patologia: {acertos_pat/total*100:.2f}%")
    print(f"   acc achado: {acertos_ach/total*100:.2f}%")
    print(
        "\n   Compare: recorte+TTA sozinho ~68.32%/94.00% | ensemble duplo (recorte+completa)+TTA ~71.05%/94.00% | "
        "multivista sozinho ~67.50%/94.85%."
    )


if __name__ == "__main__":
    main()
