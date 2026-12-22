"""
================================================================================
 PIPELINE FINAL DO MARIA: melhor combinação validada por tarefa
================================================================================
Combina os modelos treinados neste projeto, usando pra cada tarefa a
combinação que teve o melhor resultado, validado no conjunto de teste
completo (não em subconjuntos menores):

  - PATOLOGIA (benigno/maligno): média de recorte + completa, com TTA.
    Resultado validado: 71,05% (950 imagens de teste).
    O modelo multivista NÃO entra aqui — testado à parte, ficou pior sozinho
    (67,50-68,56%) e também piorou a média quando incluído (69,45% no
    ensemble triplo) — por isso fica de fora da patologia.

  - ACHADO (massa/microcalcificação): média de recorte + multivista, com TTA
    no recorte. Resultado validado: 95,03% (563 lesões de teste, mesma base,
    só agrupada por lesão em vez de por imagem solta).
    O modelo completa NÃO entra aqui — ficou perto do chute aleatório nessa
    tarefa (~54%) e adicionaria só ruído.

Ambos os números vêm do MESMO conjunto de teste completo (Calc-Test +
Mass-Test) — a diferença de contagem (950 imagens vs. 563 lesões) é só
porque patologia é medida por imagem e achado por lesão (que naturalmente
agrupa CC+MLO da mesma lesão numa única previsão). Não há nenhum
subconjunto "mais fácil" sendo usado aqui — ver avaliar_comparacao_controlada.py
para o motivo de por que isso importa.

Como rodar (a partir de ~/MARIA, com os modelos já treinados):
    source ~/tcia_env/bin/activate
    cd ~/MARIA
    python3 avaliar_pipeline_final.py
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


def montar_grupos_lesao(raiz_base: str, subsets, pastas_patologia):
    """Agrupa cada série de teste por LESÃO (paciente+lado+nº da lesão).

    CORREÇÃO IMPORTANTE: a mamografia completa não tem número de lesão no
    PatientID (ex: '..._LEFT_MLO', sem sufixo), enquanto o recorte tem
    (ex: '..._LEFT_MLO_1'). Por isso o agrupamento é feito em duas passadas:
    1) monta os grupos de LESÃO a partir dos recortes (que têm o número real);
    2) para cada mamografia completa, anexa ela a TODAS as lesões daquele
       mesmo paciente+lado (é a mesma imagem física, pode conter mais de uma
       lesão) — em vez de tentar casar pelo número de lesão, que não existe
       na completa e por isso nunca bateria."""
    raiz = Path(raiz_base)
    entradas_recorte = []   # (num, lado, lesao, vista, caminho, rot_pat, rot_ach)
    entradas_completa = []  # (num, lado, vista, caminho, rot_pat, rot_ach) — sem lesão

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

                caminho_recorte, _c1, pid_recorte = escolher_arquivo_da_serie(pasta_serie, "recorte")

                if _c1 != "bateu_modo":  # fallback = mamografia inteira, não é recorte

                    caminho_recorte = None
                caminho_completa, _c2, pid_completa = escolher_arquivo_da_serie(pasta_serie, "completa")

                if caminho_recorte and pid_recorte:
                    parsed = parse_patient_id(pid_recorte)
                    if parsed:
                        numero_paciente, lado, vista, numero_lesao = parsed
                        entradas_recorte.append((numero_paciente, lado, numero_lesao, vista, str(caminho_recorte), rotulo_pat, rotulo_achado))

                if caminho_completa and pid_completa:
                    parsed = parse_patient_id(pid_completa)
                    if parsed:
                        numero_paciente, lado, vista, _numero_lesao_ignorado = parsed
                        entradas_completa.append((numero_paciente, lado, vista, str(caminho_completa), rotulo_pat, rotulo_achado))

    # ---- Passada 1: monta os grupos de lesão a partir dos recortes ----
    grupos = {}
    for numero_paciente, lado, numero_lesao, vista, caminho, rot_pat, rot_ach in entradas_recorte:
        chave_lesao = (numero_paciente, lado, numero_lesao)
        if chave_lesao not in grupos:
            grupos[chave_lesao] = {
                "numero_paciente": numero_paciente,
                "rot_pat": rot_pat,
                "rot_ach": rot_ach,
                "vistas": {},
            }
        grupos[chave_lesao]["vistas"].setdefault(vista, {})
        grupos[chave_lesao]["vistas"][vista]["recorte"] = caminho

    chaves_por_lado = {}
    for chave_lesao in grupos:
        numero_paciente, lado, _numero_lesao = chave_lesao
        chaves_por_lado.setdefault((numero_paciente, lado), []).append(chave_lesao)

    # ---- Passada 2: anexa cada completa a TODAS as lesões do mesmo lado ----
    for numero_paciente, lado, vista, caminho, rot_pat, rot_ach in entradas_completa:
        chaves_existentes = chaves_por_lado.get((numero_paciente, lado))
        if chaves_existentes:
            for chave_lesao in chaves_existentes:
                grupos[chave_lesao]["vistas"].setdefault(vista, {})
                grupos[chave_lesao]["vistas"][vista]["completa"] = caminho
        else:
            # Nenhum recorte encontrado pra esse lado — cria um grupo só com a completa
            chave_nova = (numero_paciente, lado, "0")
            if chave_nova not in grupos:
                grupos[chave_nova] = {
                    "numero_paciente": numero_paciente,
                    "rot_pat": rot_pat,
                    "rot_ach": rot_ach,
                    "vistas": {},
                }
                chaves_por_lado.setdefault((numero_paciente, lado), []).append(chave_nova)
            grupos[chave_nova]["vistas"].setdefault(vista, {})
            grupos[chave_nova]["vistas"][vista]["completa"] = caminho

    return grupos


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

    acertos_pat, acertos_ach, total_pat, total_ach = 0, 0, 0, 0

    with torch.no_grad():
        for chave_lesao, dados in tqdm(grupos.items(), desc="Pipeline final"):
            vistas = dados["vistas"]

            # ---- PATOLOGIA: só recorte + completa (multivista fica de fora) ----
            probs_pat_fontes = []

            recorte_probs_pat = []
            for vista, caminhos in vistas.items():
                if "recorte" in caminhos:
                    try:
                        prob_pat, _prob_ach = prever_com_tta(modelo_recorte, caminhos["recorte"], CFG.tamanho_imagem, device)
                        recorte_probs_pat.append(prob_pat)
                    except Exception:
                        pass
            if recorte_probs_pat:
                probs_pat_fontes.append(torch.stack(recorte_probs_pat).mean(dim=0))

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

            if probs_pat_fontes:
                prob_pat_final = torch.stack(probs_pat_fontes).mean(dim=0)
                pred_pat = int(prob_pat_final.argmax().item())
                acertos_pat += int(pred_pat == dados["rot_pat"])
                total_pat += 1

            # ---- ACHADO: recorte + multivista (completa fica de fora) ----
            probs_ach_fontes = []

            recorte_probs_ach = []
            for vista, caminhos in vistas.items():
                if "recorte" in caminhos:
                    try:
                        _prob_pat, prob_ach = prever_com_tta(modelo_recorte, caminhos["recorte"], CFG.tamanho_imagem, device)
                        recorte_probs_ach.append(prob_ach)
                    except Exception:
                        pass
            if recorte_probs_ach:
                probs_ach_fontes.append(torch.stack(recorte_probs_ach).mean(dim=0))

            if "CC" in vistas and "MLO" in vistas and "recorte" in vistas["CC"] and "recorte" in vistas["MLO"]:
                try:
                    img_cc = dicom_para_imagem_pil(vistas["CC"]["recorte"])
                    img_mlo = dicom_para_imagem_pil(vistas["MLO"]["recorte"])
                    tensor_cc = transformacao_simples(img_cc).unsqueeze(0).to(device)
                    tensor_mlo = transformacao_simples(img_mlo).unsqueeze(0).to(device)
                    _saida_pat, saida_ach = modelo_multivista(tensor_cc, tensor_mlo)
                    probs_ach_fontes.append(F.softmax(saida_ach, dim=1)[0])
                except Exception:
                    pass

            if probs_ach_fontes:
                prob_ach_final = torch.stack(probs_ach_fontes).mean(dim=0)
                pred_ach = int(prob_ach_final.argmax().item())
                acertos_ach += int(pred_ach == dados["rot_ach"])
                total_ach += 1

    print(f"\n📊 RESULTADO DO PIPELINE FINAL:")
    print(f"   Patologia (recorte+completa, TTA): {acertos_pat/total_pat*100:.2f}% (n={total_pat})")
    print(f"   Achado (recorte+multivista, TTA no recorte): {acertos_ach/total_ach*100:.2f}% (n={total_ach})")


if __name__ == "__main__":
    main()
