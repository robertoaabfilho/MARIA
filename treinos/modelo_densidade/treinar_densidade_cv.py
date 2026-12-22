"""
Classificador de DENSIDADE com validação cruzada (5 dobras por paciente) — escolha de configuração estável.

Configurações comparáveis (mesmas dobras, mesma semente):
  --preproc padrao | mama        imagens_ (percentis 1-99) ou imagens_mama/ (só a mama, contraste da mama)
  --amostragem nao | balanceada  balanceada = sobreamostra por (fonte, densidade): cada grupo pesa ~ sqrt(n)
  --tam 512 | 768
A métrica de escolha é a do conjunto OOF (fora-da-dobra) de todas as imagens de treino:
kappa ponderado, densa × não densa e sensibilidade da densidade 4, separadas por fonte (filme/digital).
O modelo final é o CONJUNTO das 5 dobras. O teste só é aberto com --avaliar_teste (use só na configuração escolhida).

  --arquitetura resnet50 | mammoclip_b2 | convnext_tiny   codificador (pré-treino: ImageNet, MAMOGRAFIA, ImageNet)
Uso:  python3 treinar_densidade_cv.py --nome cv_base --preproc padrao --amostragem nao
Saída: <nome>_dobra_{1..5}.pth, <nome>.json (OOF e, se pedido, teste), <nome>_oof.npz (probabilidades OOF,
para comparação pareada em comparar_encoders.py)
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from treinar_densidade import AQUI, Dados, metricas, prever, rotulos
from treinar_densidade import criar_modelo as criar_resnet50

LEGADO = Path.home() / "MARIA/treinos/modelo_patologia/legado"
PESOS_MAMMOCLIP = Path.home() / "MARIA/pesos_base/mammoclip/b2-model-best-epoch-10.tar"
LR_PADRAO = {"resnet50": 3e-4, "mammoclip_b2": 1e-4, "convnext_tiny": 1e-4}


class EncoderMaisCabeca(nn.Module):
    def __init__(self, encoder, n=4):
        super().__init__()
        self.encoder, self.fc = encoder, nn.Linear(encoder.num_features, n)

    def forward(self, x):
        return self.fc(self.encoder(x))


def criar_modelo(arquitetura="resnet50", pretreino=True):
    """4 classes (densidade 1-4). mammoclip_b2 = EfficientNet-B2 pré-treinada em MAMOGRAFIAS (Mammo-CLIP)."""
    if arquitetura == "resnet50":
        return criar_resnet50(pretreino)
    if arquitetura == "convnext_tiny":
        from torchvision import models
        m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretreino else None)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, 4)
        return m
    if arquitetura == "mammoclip_b2":
        import sys
        sys.path.insert(0, str(LEGADO))
        import mammoclip_util as U
        enc = U.carregar_encoder_ep(str(PESOS_MAMMOCLIP), "b2") if pretreino else U.criar_encoder_ep("b2")
        return EncoderMaisCabeca(enc)
    raise ValueError(arquitetura)


def resumo(y, p, fonte):
    out = {"todas": metricas(y, p)}
    for f in ("cbis", "cdd_cesm"):
        m = fonte == f
        if m.any():
            out[f] = metricas(y[m], p[m])
    return out


def texto(r):
    return " | ".join(f"{k}: kappa {v['kappa_ponderado']:.3f} d×n {v['acc_densa_vs_nao'] * 100:.1f}% "
                      f"dens4 {v['sens_densidade4'] * 100:.0f}%" for k, v in r.items())


def treinar_dobra(dados_tr, dados_va, args, device, caminho):
    modelo = criar_modelo(args.arquitetura).to(device)
    opt = torch.optim.AdamW(modelo.parameters(), lr=args.lr, weight_decay=1e-4)
    if args.amostragem == "balanceada":
        grupos = [f"{f}_{y}" for f, y in zip(dados_tr.fonte, dados_tr.y)]
        cont = pd.Series(grupos).value_counts()
        pesos = [1.0 / np.sqrt(cont[g]) for g in grupos]          # grupo pesa ~ sqrt(n)
        amostrador = torch.utils.data.WeightedRandomSampler(pesos, num_samples=len(pesos), replacement=True)
        dl = torch.utils.data.DataLoader(dados_tr, batch_size=16, sampler=amostrador, num_workers=6, drop_last=True)
    else:
        dl = torch.utils.data.DataLoader(dados_tr, batch_size=16, shuffle=True, num_workers=6, drop_last=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epocas * len(dl), pct_start=0.1)
    melhor, p_melhor = -1, None
    for ep in range(1, args.epocas + 1):
        modelo.train()
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                perda = F.cross_entropy(modelo(x).float(), y, label_smoothing=0.1)
            opt.zero_grad(); perda.backward(); opt.step(); sched.step()
        # escolha da época: média do kappa das ÚLTIMAS épocas é mais estável; aqui guardamos a melhor época
        # pelo kappa da dobra de validação (agora com ~580 imagens, 5x mais que antes)
        if ep >= args.epocas // 2:
            p = prever(modelo, dados_va, device)
            k = metricas(dados_va.y, p)["kappa_ponderado"]
            if k > melhor:
                melhor, p_melhor = k, p
                torch.save(modelo.state_dict(), caminho)
    return p_melhor


def treinar_tudo(args, treino, rot, pasta_img, device):
    todos = Dados(list(treino.chave), rot, pasta_img, False, args.tam)   # carrega uma vez
    oof = np.zeros((len(treino), 4), np.float32)
    t0 = time.time()
    for d in range(args.dobras):
        idx_tr = np.where(treino.dobra != d)[0]; idx_va = np.where(treino.dobra == d)[0]
        dtr, dva = Dados.__new__(Dados), Dados.__new__(Dados)
        for obj, idx, tr in ((dtr, idx_tr, True), (dva, idx_va, False)):
            obj.chaves = [todos.chaves[i] for i in idx]; obj.y = [todos.y[i] for i in idx]
            obj.img = [todos.img[i] for i in idx]; obj.treino = tr
            obj.fonte = treino.fonte.to_numpy()[idx]
        oof[idx_va] = treinar_dobra(dtr, dva, args, device, AQUI / f"{args.nome}_dobra_{d + 1}.pth")
        print(f"dobra {d + 1}/{args.dobras} pronta ({(time.time() - t0) / 60:.0f} min)", flush=True)

    y = np.asarray(todos.y); fonte = treino.fonte.to_numpy()
    res = {"config": vars(args), "oof": resumo(y, oof, fonte)}
    np.savez(AQUI / f"{args.nome}_oof.npz", p=oof, y=y, fonte=fonte, paciente=treino.paciente.to_numpy(),
             chave=treino.chave.to_numpy(), dobra=treino.dobra.to_numpy())
    print(f"OOF ({len(y)} imagens): {texto(res['oof'])}", flush=True)
    return res



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nome", required=True)
    ap.add_argument("--preproc", choices=["padrao", "mama"], default="padrao")
    ap.add_argument("--amostragem", choices=["nao", "balanceada"], default="nao")
    ap.add_argument("--tam", type=int, default=512)
    ap.add_argument("--epocas", type=int, default=15)
    ap.add_argument("--lr", type=float, default=None, help="padrão por arquitetura (LR_PADRAO)")
    ap.add_argument("--arquitetura", choices=list(LR_PADRAO), default="resnet50")
    ap.add_argument("--dobras", type=int, default=5)
    ap.add_argument("--semente", type=int, default=42)
    ap.add_argument("--avaliar_teste", action="store_true")
    ap.add_argument("--so_teste", action="store_true", help="não treina: só avalia no teste os modelos já salvos")
    ap.add_argument("--dados", default=os.path.expanduser("~/MARIA/dados/preparados/deteccao"))
    ap.add_argument("--cbis", default=os.path.expanduser("~/CBIS_DDSM"))
    ap.add_argument("--cdd_xlsx", default=os.path.expanduser(
        "~/MARIA/dados/cdd_cesm/Radiology-manual-annotations.xlsx"))
    args = ap.parse_args()
    if args.lr is None:
        args.lr = LR_PADRAO[args.arquitetura]
    random.seed(args.semente); np.random.seed(args.semente); torch.manual_seed(args.semente)

    pasta = Path(args.dados)
    pasta_img = pasta / ("imagens_mama" if args.preproc == "mama" else "imagens")
    rot = rotulos(args.cbis, args.cdd_xlsx)
    a = pd.concat([pd.read_csv(pasta / "anotacoes.csv").assign(fonte="cbis"),
                   pd.read_csv(pasta / "anotacoes_cdd.csv")]).drop_duplicates("chave")
    a = a[a.chave.isin(rot)].reset_index(drop=True)
    a["paciente"] = np.where(a.fonte == "cbis", a.chave.str.extract(r"P_(\d+)_")[0], "CDD" + a.paciente_cdd.astype(str))
    treino = a[a.divisao == "treino"].reset_index(drop=True)
    pac = sorted(treino.paciente.unique())
    random.Random(args.semente).shuffle(pac)
    dobra_de = {p: i % args.dobras for i, p in enumerate(pac)}
    treino["dobra"] = treino.paciente.map(dobra_de)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.so_teste:
        res = json.load(open(AQUI / f"{args.nome}.json"))
        args.avaliar_teste = True
    else:
        res = treinar_tudo(args, treino, rot, pasta_img, device)
    if args.avaliar_teste:
        teste = a[a.divisao == "teste"]
        dte = Dados(list(teste.chave), rot, pasta_img, False, args.tam)
        p = np.zeros((len(dte), 4), np.float32)
        for d in range(args.dobras):
            m = criar_modelo(args.arquitetura, pretreino=False).to(device)
            m.load_state_dict(torch.load(AQUI / f"{args.nome}_dobra_{d + 1}.pth", map_location=device))
            p += prever(m, dte, device) / args.dobras
        res["teste"] = resumo(np.asarray(dte.y), p, teste.fonte.to_numpy())
        print(f"TESTE ({len(dte)} imagens, conjunto das {args.dobras} dobras): {texto(res['teste'])}")
    json.dump(res, open(AQUI / f"{args.nome}.json", "w"), indent=2, default=str)


if __name__ == "__main__":
    main()
