"""
Inspeciona o checkpoint do Mammo-CLIP ANTES de treinar: mostra o conteúdo, a configuração
(para confirmar B2/B5, tamanho de entrada e normalização) e quantos pesos casam com cada
EfficientNet do timm.

    python3 inspecionar_mammoclip.py caminho/para/b2-model-best-epoch-10.tar
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mammoclip_util as U  # noqa: E402


def main():
    if len(sys.argv) < 2:
        raise SystemExit("uso: python3 inspecionar_mammoclip.py <arquivo.tar>")
    caminho = sys.argv[1]
    ckpt = torch.load(caminho, map_location="cpu", weights_only=False)
    print("Tipo:", type(ckpt).__name__)
    if isinstance(ckpt, dict):
        print("Chaves de topo:", list(ckpt.keys())[:20])
        for k, v in ckpt.items():
            if k not in ("model", "state_dict", "optimizer", "scheduler") and not hasattr(v, "shape"):
                txt = str(v)
                print(f"  [{k}] {txt[:1500]}{' ...' if len(txt) > 1500 else ''}")
    estado = U.extrair_estado(ckpt)
    formas = {k: tuple(v.shape) for k, v in estado.items() if hasattr(v, "shape")}
    print(f"\nPesos no estado: {len(formas)}")
    prefixos = {}
    for k in formas:
        p = ".".join(k.split(".")[:2])
        prefixos[p] = prefixos.get(p, 0) + 1
    print("Prefixos mais comuns:")
    for p, n in sorted(prefixos.items(), key=lambda x: -x[1])[:12]:
        print(f"   {p:<50} {n}")
    print("\nPrimeiras 12 chaves:")
    for k in list(formas)[:12]:
        print("  ", k, formas[k])

    print("\nCarregamento com efficientnet_pytorch (formato nativo do Mammo-CLIP):")
    for variante in ("b2", "b5"):
        try:
            enc = U.criar_encoder_ep(variante)
            sd = enc.net.state_dict()
            img = {k[len("image_encoder."):]: v for k, v in estado.items() if k.startswith("image_encoder.")}
            ok = sum(1 for k, v in img.items() if k in sd and tuple(sd[k].shape) == tuple(v.shape))
            print(f"   efficientnet-{variante}: {ok}/{len(img)} pesos do checkpoint casam (modelo tem {len(sd)})")
        except ImportError:
            print("   (instale: pip install efficientnet_pytorch)")
            break

    print("\nCasamento com EfficientNets do timm (só informativo):")
    import timm
    for variante, nomes in U.VARIANTES_TIMM.items():
        for nome in nomes:
            enc = timm.create_model(nome, pretrained=False, num_classes=0)
            fm = {k: tuple(v.shape) for k, v in enc.state_dict().items()
                  if not U.eh_peso_do_classificador(k) and not k.endswith("num_batches_tracked")}
            casados, faltando = U.casar_pesos(fm, formas)
            print(f"   {nome:<26} {len(casados):>4}/{len(fm):<4} ({len(casados) / max(1, len(fm)) * 100:5.1f}%)"
                  + (f"   ex. faltando: {faltando[:2]}" if faltando else ""))


if __name__ == "__main__":
    main()
