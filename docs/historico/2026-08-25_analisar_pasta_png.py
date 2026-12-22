"""
================================================================================
 ANALISAR PASTA DE IMAGENS PNG — Diagnóstico MARIA (patologia + achado)
================================================================================
Recebe uma pasta com imagens PNG (ou JPG) de mamografia e roda o modelo MARIA
em cada uma, entregando:
  - Patologia:      Benigno vs Maligno, com a probabilidade de cada um
  - Tipo de achado:  Massa/Nódulo vs Microcalcificação, com a probabilidade

O script pergunta (ou aceita via --tipo) se as imagens são RECORTES de lesão
ou MAMOGRAFIAS COMPLETAS, e carrega o modelo certo pra cada caso:
  1 - Recorte de lesão    -> resnet50_multitask_mama_do_zero.pth  (melhor modelo: ~68% patologia / 94% achado com TTA)
  2 - Mamografia completa -> resnet50_multitask_mama_completa.pth (mais fraco, principalmente em achado)

Cada imagem passa por 5 vistas aumentadas (original, 2 flips, 2 rotações) e o
resultado final é a média das probabilidades entre elas (TTA), o mesmo método
usado na avaliação final do projeto.

Como rodar (a partir de ~/MARIA):
    source ~/tcia_env/bin/activate
    cd ~/MARIA
    python3 analisar_pasta_png.py --pasta /caminho/para/pasta/com/imagens

Gera um relatório no console E um arquivo CSV (diagnosticos_maria.csv, por
padrão, dentro da própria pasta analisada) com todos os resultados.
================================================================================
"""

import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

from treinar_maria_cbis_ddsm import CFG, MultiTaskResNet50

NORMALIZE = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
EXTENSOES_VALIDAS = (".png", ".jpg", ".jpeg")

NOMES_PATOLOGIA = {0: "Benigno", 1: "Maligno"}
NOMES_ACHADO = {0: "Massa/Nódulo", 1: "Microcalcificação"}


def transformacoes_tta(tamanho: int):
    """5 vistas fixas (não aleatórias): original, 2 flips, 2 rotações — a
    média das probabilidades entre elas costuma dar um resultado mais estável
    do que uma única passada pela imagem."""
    base = transforms.Compose([transforms.Resize((tamanho, tamanho)), transforms.ToTensor(), NORMALIZE])
    return [
        lambda img: base(img),
        lambda img: base(transforms.functional.hflip(img)),
        lambda img: base(transforms.functional.vflip(img)),
        lambda img: base(transforms.functional.rotate(img, 10)),
        lambda img: base(transforms.functional.rotate(img, -10)),
    ]


def analisar_imagem(modelo, caminho_imagem: Path, tamanho: int, device):
    imagem_pil = Image.open(caminho_imagem).convert("RGB")
    vistas = transformacoes_tta(tamanho)
    tensores = torch.stack([v(imagem_pil) for v in vistas]).to(device)

    with torch.no_grad():
        saida_pat, saida_ach = modelo(tensores)
        prob_pat = F.softmax(saida_pat, dim=1).mean(dim=0).cpu()
        prob_ach = F.softmax(saida_ach, dim=1).mean(dim=0).cpu()

    pred_pat = int(prob_pat.argmax().item())
    pred_ach = int(prob_ach.argmax().item())

    return {
        "arquivo": caminho_imagem.name,
        "patologia_predita": NOMES_PATOLOGIA[pred_pat],
        "prob_benigno": round(prob_pat[0].item() * 100, 2),
        "prob_maligno": round(prob_pat[1].item() * 100, 2),
        "achado_predito": NOMES_ACHADO[pred_ach],
        "prob_massa_nodulo": round(prob_ach[0].item() * 100, 2),
        "prob_microcalcificacao": round(prob_ach[1].item() * 100, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Analisa uma pasta de imagens PNG/JPG de mamografia com o modelo MARIA.")
    parser.add_argument("--pasta", required=True, help="Caminho da pasta com as imagens PNG/JPG a analisar.")
    parser.add_argument(
        "--modelo", default=None,
        help="Caminho do modelo .pth a usar. Se não informado, é escolhido automaticamente a partir de --tipo.",
    )
    parser.add_argument(
        "--tipo", choices=["recorte", "completa"], default=None,
        help="'recorte' = imagens focadas na região suspeita | 'completa' = mamografia inteira. "
             "Se não informado, o script pergunta interativamente.",
    )
    parser.add_argument(
        "--saida_csv", default=None,
        help="Caminho do CSV de saída (padrão: diagnosticos_maria.csv dentro da própria pasta analisada).",
    )
    args = parser.parse_args()

    # ---- Escolhe o tipo de imagem (recorte vs completa) ----
    tipo = args.tipo
    if tipo is None:
        print("Que tipo de imagem tem nessa pasta?")
        print("  1 - Recortes de lesão (imagem focada na região suspeita)")
        print("  2 - Mamografias completas (a mama inteira)")
        while tipo not in ("recorte", "completa"):
            escolha = input("Escolha 1 ou 2: ").strip()
            if escolha == "1":
                tipo = "recorte"
            elif escolha == "2":
                tipo = "completa"
            else:
                print("Opção inválida, digite 1 ou 2.")

    modelo_por_tipo = {
        "recorte": str(Path(CFG.modelo_saida).parent / "resnet50_multitask_mama_do_zero.pth"),
        "completa": str(Path(CFG.modelo_saida).parent / "resnet50_multitask_mama_completa.pth"),
    }
    caminho_modelo = args.modelo or modelo_por_tipo[tipo]
    print(f"\n✔ Tipo selecionado: {'recorte de lesão' if tipo == 'recorte' else 'mamografia completa'}")

    pasta = Path(args.pasta).expanduser()
    if not pasta.is_dir():
        raise SystemExit(f"❌ Pasta não encontrada: {pasta}")

    caminho_saida_csv = Path(args.saida_csv).expanduser() if args.saida_csv else pasta / "diagnosticos_maria.csv"

    imagens = sorted([p for p in pasta.iterdir() if p.is_file() and p.suffix.lower() in EXTENSOES_VALIDAS])
    if not imagens:
        raise SystemExit(f"❌ Nenhuma imagem PNG/JPG encontrada em: {pasta}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Dispositivo: {device}")
    print(f"📂 {len(imagens)} imagem(ns) encontrada(s) em: {pasta}")

    print(f"\n🧠 Carregando modelo: {caminho_modelo}")
    modelo = MultiTaskResNet50(pesos_imagenet=False, dropout=0.0).to(device)
    modelo.load_state_dict(torch.load(caminho_modelo, map_location=device))
    modelo.eval()

    resultados = []
    print("\n🔎 Analisando imagens (5 vistas por imagem — TTA)...")
    for caminho_imagem in tqdm(imagens, desc="Diagnóstico"):
        try:
            resultado = analisar_imagem(modelo, caminho_imagem, CFG.tamanho_imagem, device)
            resultados.append(resultado)
        except Exception as e:
            print(f"⚠️  Falha ao processar {caminho_imagem.name}: {e}")

    # ---- Relatório no console ----
    print("\n" + "=" * 78)
    print("📊 RELATÓRIO DE DIAGNÓSTICO — PROJETO MARIA")
    print("=" * 78)
    for r in resultados:
        print(f"\n📷 {r['arquivo']}")
        print(f"   Patologia: {r['patologia_predita']}  (Benigno: {r['prob_benigno']}% | Maligno: {r['prob_maligno']}%)")
        if tipo == "recorte":
            print(
                f"   Achado:    {r['achado_predito']}  "
                f"(Massa/Nódulo: {r['prob_massa_nodulo']}% | Microcalcificação: {r['prob_microcalcificacao']}%)"
            )
        else:
            print(
                f"   Achado:    {r['achado_predito']}  "
                f"(Massa/Nódulo: {r['prob_massa_nodulo']}% | Microcalcificação: {r['prob_microcalcificacao']}%)  "
                "⚠️ baixa confiabilidade nesse tipo de imagem, ver aviso abaixo"
            )
    print("\n" + "=" * 78)

    # ---- Salva CSV ----
    with open(caminho_saida_csv, "w", newline="", encoding="utf-8") as f:
        campos = [
            "arquivo", "patologia_predita", "prob_benigno", "prob_maligno",
            "achado_predito", "prob_massa_nodulo", "prob_microcalcificacao",
        ]
        writer = csv.DictWriter(f, fieldnames=campos)
        writer.writeheader()
        writer.writerows(resultados)

    print(f"\n💾 Relatório salvo em: {caminho_saida_csv}")
    if tipo == "completa":
        print(
            "\n⚠️  Lembrete: o modelo treinado para mamografias completas teve acurácia bem mais "
            "baixa em achado nos testes (perto do chute aleatório — a lesão é um detalhe minúsculo "
            "na imagem inteira). O diagnóstico de PATOLOGIA é mais confiável que o de ACHADO nesse modo."
        )


if __name__ == "__main__":
    main()
