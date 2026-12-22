"""
================================================================================
 COMPARAÇÃO CONTROLADA: recorte-por-máscara vs. ensemble (recorte+completa)
================================================================================
Os 73,74% do modelo de máscara foram medidos em 377 casos (só os que têm
completa+máscara pareadas), enquanto os 71,05% do ensemble foram medidos nos
950 casos do modo 'recorte'. Como são conjuntos DIFERENTES de imagens, essa
comparação direta não é totalmente justa para nenhum dos dois lados.

Este script identifica, para cada um dos 377 casos que o modelo de máscara
consegue processar, o recorte "de fábrica" e a mamografia completa
correspondentes à MESMA lesão exata (via PatientID) — e roda os DOIS métodos
(máscara e ensemble) só nesses casos em comum, com TTA nos dois.

Como rodar (a partir de ~/MARIA, com os modelos já treinados):
    source ~/tcia_env/bin/activate
    cd ~/MARIA
    python3 avaliar_comparacao_controlada.py
================================================================================
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision import transforms
from tqdm import tqdm

from treinar_maria_cbis_ddsm import CFG, MultiTaskResNet50, dicom_para_imagem_pil, escolher_arquivo_da_serie
from treinar_maria_multivista import parse_patient_id
from recorte_por_mascara import montar_pares_mascara, recorte_guiado_por_mascara
from treinar_patologia_mascara import PatologiaResNet50, MODELO_SAIDA_PADRAO as MODELO_MASCARA_PADRAO, MARGEM_FRAC_PADRAO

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


def prever_imagem_com_tta(modelo, imagem_pil, tamanho: int, device, duas_saidas: bool = False):
    """duas_saidas=True para modelos multitarefa (retorna prob_pat, prob_ach);
    False para modelos single-task de patologia (retorna só prob_pat)."""
    vistas = transformacoes_tta(tamanho)
    tensores = torch.stack([v(imagem_pil) for v in vistas]).to(device)
    if duas_saidas:
        saida_pat, saida_ach = modelo(tensores)
        return F.softmax(saida_pat, dim=1).mean(dim=0), F.softmax(saida_ach, dim=1).mean(dim=0)
    saida_pat = modelo(tensores)
    return F.softmax(saida_pat, dim=1).mean(dim=0), None


def montar_lookup_recorte_completa(raiz_base: str, subsets, pastas_patologia):
    """Varre a base UMA VEZ e monta dois dicionários:
      lookup_recorte[(num,lado,vista,lesao)] = caminho  — o recorte é POR LESÃO
        (tem o mesmo sufixo numérico que a máscara da mesma lesão).
      lookup_completa[(num,lado,vista)] = caminho        — a mamografia completa
        NÃO tem sufixo de lesão (uma mesma completa pode conter várias lesões),
        por isso essa chave tem só 3 campos, sem o número da lesão."""
    raiz = Path(raiz_base)
    lookup_recorte = {}
    lookup_completa = {}

    for subset in subsets:
        pasta_subset = raiz / subset
        if not pasta_subset.exists():
            continue
        for nome_pasta_pat in pastas_patologia:
            pasta_pat = pasta_subset / nome_pasta_pat
            if not pasta_pat.exists():
                continue
            for pasta_serie in pasta_pat.iterdir():
                if not pasta_serie.is_dir():
                    continue

                caminho_recorte, _c1, pid_recorte = escolher_arquivo_da_serie(pasta_serie, "recorte")

                if _c1 != "bateu_modo":  # fallback = mamografia inteira, não é recorte

                    caminho_recorte = None
                if caminho_recorte and pid_recorte:
                    parsed = parse_patient_id(pid_recorte)
                    if parsed:
                        lookup_recorte[parsed] = str(caminho_recorte)  # (num,lado,vista,lesao)

                caminho_completa, _c2, pid_completa = escolher_arquivo_da_serie(pasta_serie, "completa")
                if caminho_completa and pid_completa:
                    parsed = parse_patient_id(pid_completa)
                    if parsed:
                        chave_sem_lesao = parsed[:3]  # (num,lado,vista) — completa não tem lesão específica
                        lookup_completa[chave_sem_lesao] = str(caminho_completa)

    return lookup_recorte, lookup_completa


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo_mascara", default=MODELO_MASCARA_PADRAO)
    parser.add_argument("--modelo_recorte", default=CFG.modelo_saida)
    parser.add_argument("--modelo_completa", default=str(Path(CFG.modelo_saida).parent / "resnet50_multitask_mama_completa.pth"))
    parser.add_argument("--margem_frac", type=float, default=MARGEM_FRAC_PADRAO)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Dispositivo: {device}")

    print("\n📂 Montando os pares completa+máscara (conjunto do modelo de máscara)...")
    pares_mascara = montar_pares_mascara(CFG.raiz_base, CFG.subsets_teste, CFG.pastas_patologia)
    print(f"   -> {len(pares_mascara)} casos.")

    print("\n📂 Montando o lookup de recorte/completa 'de fábrica' por lesão...")
    lookup_recorte, lookup_completa = montar_lookup_recorte_completa(CFG.raiz_base, CFG.subsets_teste, CFG.pastas_patologia)
    print(f"   -> {len(lookup_recorte)} recortes | {len(lookup_completa)} mamografias completas indexadas.")

    print("\n🧠 Carregando os modelos...")
    modelo_mascara = PatologiaResNet50(pesos_imagenet=False, dropout=0.0).to(device)
    modelo_mascara.load_state_dict(torch.load(args.modelo_mascara, map_location=device))
    modelo_mascara.eval()

    modelo_recorte = MultiTaskResNet50(pesos_imagenet=False, dropout=0.0).to(device)
    modelo_recorte.load_state_dict(torch.load(args.modelo_recorte, map_location=device))
    modelo_recorte.eval()

    modelo_completa = MultiTaskResNet50(pesos_imagenet=False, dropout=0.0).to(device)
    modelo_completa.load_state_dict(torch.load(args.modelo_completa, map_location=device))
    modelo_completa.eval()

    # ---- Monta a lista de casos EM COMUM (têm máscara E recorte-de-fábrica E completa) ----
    casos_comuns = []
    sem_recorte_correspondente = 0
    for par in pares_mascara:
        parsed = parse_patient_id(par["patient_id"])
        if parsed is None:
            continue
        caminho_recorte = lookup_recorte.get(parsed)                    # chave completa (num,lado,vista,lesao)
        caminho_completa_ensemble = lookup_completa.get(parsed[:3])     # chave sem lesão (num,lado,vista)
        if caminho_recorte is None or caminho_completa_ensemble is None:
            sem_recorte_correspondente += 1
            continue
        casos_comuns.append({
            **par,
            "caminho_recorte_fabrica": caminho_recorte,
            "caminho_completa_ensemble": caminho_completa_ensemble,
        })

    print(
        f"\n⚖️  Casos em comum (têm máscara + recorte-de-fábrica + completa, todos da mesma lesão): "
        f"{len(casos_comuns)} de {len(pares_mascara)} "
        f"({sem_recorte_correspondente} descartados por faltar recorte/completa correspondente)."
    )

    if not casos_comuns:
        raise SystemExit("❌ Nenhum caso em comum encontrado — não dá pra fazer a comparação controlada.")

    acertos_mascara, acertos_ensemble = 0, 0
    total = 0

    with torch.no_grad():
        for caso in tqdm(casos_comuns, desc="Comparação controlada"):
            try:
                # ---- Método 1: recorte guiado por máscara ----
                imagem_mascara = recorte_guiado_por_mascara(caso["caminho_completa"], caso["caminho_mascara"], args.margem_frac)
                prob_pat_mascara, _ = prever_imagem_com_tta(modelo_mascara, imagem_mascara, CFG.tamanho_imagem, device, duas_saidas=False)

                # ---- Método 2: ensemble recorte+completa (o que já usamos) ----
                imagem_recorte = dicom_para_imagem_pil(caso["caminho_recorte_fabrica"])
                imagem_completa = dicom_para_imagem_pil(caso["caminho_completa_ensemble"])
                prob_pat_recorte, _ = prever_imagem_com_tta(modelo_recorte, imagem_recorte, CFG.tamanho_imagem, device, duas_saidas=True)
                prob_pat_completa, _ = prever_imagem_com_tta(modelo_completa, imagem_completa, CFG.tamanho_imagem, device, duas_saidas=True)
                prob_pat_ensemble = (prob_pat_recorte + prob_pat_completa) / 2
            except Exception as e:
                print(f"⚠️  Falha no caso {caso['patient_id']}: {e}")
                continue

            pred_mascara = int(prob_pat_mascara.argmax().item())
            pred_ensemble = int(prob_pat_ensemble.argmax().item())

            acertos_mascara += int(pred_mascara == caso["rot_pat"])
            acertos_ensemble += int(pred_ensemble == caso["rot_pat"])
            total += 1

    print(f"\n📊 RESULTADO DA COMPARAÇÃO CONTROLADA (n={total} lesões, EXATAMENTE as mesmas para os dois métodos):")
    print(f"   Recorte guiado por máscara: {acertos_mascara/total*100:.2f}%")
    print(f"   Ensemble (recorte+completa): {acertos_ensemble/total*100:.2f}%")
    diferenca = (acertos_mascara - acertos_ensemble) / total * 100
    print(f"   Diferença: {'+' if diferenca >= 0 else ''}{diferenca:.2f} pontos a favor de {'máscara' if diferenca >= 0 else 'ensemble'}")


if __name__ == "__main__":
    main()
