"""
Treina o classificador de DENSIDADE MAMÁRIA do MARIA (BI-RADS 1-4 = ACR A-D) a partir da mamografia completa.

Dados: as mesmas mamografias reduzidas do conjunto de detecção (~/MARIA/dados/preparados/deteccao/imagens):
  - CBIS-DDSM: breast_density das planilhas *_case_description_*.csv (1-4; 0 é descartado)
  - CDD-CESM : "Breast density (ACR)" da planilha de anotações (A-D -> 1-4; "_" é descartado)
Divisão: a mesma da detecção (por paciente). Validação: 10% dos pacientes do treino.
Modelo: ResNet-50 (ImageNet), entrada TAM x TAM, 4 classes. Escolha da época pelo kappa ponderado na validação.

Uso:  python3 treinar_densidade.py [--dados ~/MARIA/dados/preparados/deteccao] [--epocas 15] [--tam 512] [--peso4 1.0] [--nome densidade]
  --tam    resolução da entrada (px)
  --peso4  peso da classe 4 (extremamente densa) na perda; >1 força o modelo a reconhecê-la mais
Saída: <nome>.pth e <nome>.json (ao lado deste script), com métricas de validação e teste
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
import torchvision.transforms.functional as TF
from PIL import Image
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from torchvision import models

AQUI = Path(__file__).resolve().parent
TAM = 512
MEDIA, DESVIO = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def criar_modelo(pretreino=True):
    m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretreino else None)
    m.fc = nn.Linear(m.fc.in_features, 4)
    return m


def rotulos(raiz_cbis, xlsx_cdd):
    d = {}
    for f in ("mass_case_description_train_set", "calc_case_description_train_set",
              "mass_case_description_test_set", "calc_case_description_test_set"):
        x = pd.read_csv(Path(raiz_cbis) / f"{f}.csv")
        x.columns = [c.strip().replace(" ", "_") for c in x.columns]
        for r in x.itertuples():
            if 1 <= int(r.breast_density) <= 4:
                d[f"{r.patient_id}_{r.left_or_right_breast}_{r.image_view}"] = int(r.breast_density)
    c = pd.read_excel(xlsx_cdd, sheet_name="all")
    c = c[c.Type == "DM"]
    acr = {"A": 1, "B": 2, "C": 3, "D": 4}
    for nome, v in zip(c["Image_name"], c["Breast density (ACR)"]):
        if str(v).strip() in acr:
            d[f"CDD_{str(nome).strip()}"] = acr[str(v).strip()]
    return d


class Dados(torch.utils.data.Dataset):
    def __init__(self, chaves, rot, pasta, treino, tam=TAM):
        self.chaves, self.treino = chaves, treino
        self.y = [rot[k] - 1 for k in chaves]
        self.img = [np.asarray(Image.open(pasta / f"{k}.png").convert("L").resize((tam, tam), Image.BILINEAR))
                    for k in chaves]

    def __len__(self):
        return len(self.chaves)

    def __getitem__(self, i):
        x = torch.from_numpy(self.img[i].copy()).float().div_(255).unsqueeze(0)
        if self.treino:
            if random.random() < 0.5:
                x = x.flip(2)
            if random.random() < 0.5:
                x = x.flip(1)
            x = TF.rotate(x, random.uniform(-10, 10))
            x = (x.clamp(0, 1) ** random.uniform(0.85, 1.18)).clamp(0, 1)
        return TF.normalize(x.expand(3, -1, -1), MEDIA, DESVIO), self.y[i]


@torch.no_grad()
def prever(modelo, dados, device):
    modelo.eval()
    ps = []
    for x, _ in torch.utils.data.DataLoader(dados, batch_size=32, num_workers=4):
        x = x.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p = (F.softmax(modelo(x).float(), 1) + F.softmax(modelo(x.flip(3)).float(), 1)) / 2
        ps.append(p.cpu())
    return torch.cat(ps).numpy()


def metricas(y, p):
    pred = p.argmax(1)
    y, pred = np.asarray(y), np.asarray(pred)
    return {"n": int(len(y)), "acc": float((pred == y).mean()),
            "kappa_ponderado": float(cohen_kappa_score(y, pred, weights="linear")),
            "acc_densa_vs_nao": float(((pred >= 2) == (y >= 2)).mean()),
            "sens_densidade4": float((pred[y == 3] == 3).mean()) if (y == 3).any() else float("nan")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dados", default=os.path.expanduser("~/MARIA/dados/preparados/deteccao"))
    ap.add_argument("--cbis", default=os.path.expanduser("~/CBIS_DDSM"))
    ap.add_argument("--cdd_xlsx", default=os.path.expanduser(
        "~/MARIA/dados/cdd_cesm/Radiology-manual-annotations.xlsx"))
    ap.add_argument("--epocas", type=int, default=15)
    ap.add_argument("--lote", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--semente", type=int, default=42)
    ap.add_argument("--tam", type=int, default=TAM)
    ap.add_argument("--peso4", type=float, default=1.0)
    ap.add_argument("--nome", default="densidade")
    ap.add_argument("--arquitetura", default="resnet50", help="resnet50 | mammoclip_b2 | convnext_tiny")
    args = ap.parse_args()
    random.seed(args.semente); np.random.seed(args.semente); torch.manual_seed(args.semente)

    pasta = Path(args.dados)
    rot = rotulos(args.cbis, args.cdd_xlsx)
    a = pd.concat([pd.read_csv(pasta / "anotacoes.csv").assign(fonte="cbis"),
                   pd.read_csv(pasta / "anotacoes_cdd.csv")]).drop_duplicates("chave")
    a = a[a.chave.isin(rot)]
    a["paciente"] = np.where(a.fonte == "cbis", a.chave.str.extract(r"P_(\d+)_")[0], "CDD" + a.paciente_cdd.astype(str))
    treino_total = a[a.divisao == "treino"]
    pac = sorted(treino_total.paciente.unique())
    random.Random(args.semente).shuffle(pac)
    pac_val = set(pac[: len(pac) // 10])
    partes = {"treino": treino_total[~treino_total.paciente.isin(pac_val)],
              "validacao": treino_total[treino_total.paciente.isin(pac_val)],
              "teste": a[a.divisao == "teste"]}
    dados = {n: Dados(list(d.chave), rot, pasta / "imagens", n == "treino", args.tam) for n, d in partes.items()}
    for n, d in dados.items():
        print(f"{n}: {len(d)} imagens | por densidade {np.bincount(d.y, minlength=4).tolist()}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.arquitetura == "resnet50":
        modelo = criar_modelo().to(device)
    else:
        from treinar_densidade_cv import criar_modelo as criar_outro      # import tardio (evita ciclo)
        modelo = criar_outro(args.arquitetura).to(device)
    opt = torch.optim.AdamW(modelo.parameters(), lr=args.lr, weight_decay=1e-4)
    dl = torch.utils.data.DataLoader(dados["treino"], batch_size=args.lote, shuffle=True, num_workers=6, drop_last=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epocas * len(dl), pct_start=0.1)
    caminho = AQUI / f"{args.nome}.pth"
    pesos_classe = torch.tensor([1.0, 1.0, 1.0, args.peso4], device=device)
    melhor = -1
    for ep in range(1, args.epocas + 1):
        modelo.train()
        t0, perdas = time.time(), []
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                perda = F.cross_entropy(modelo(x).float(), y, weight=pesos_classe, label_smoothing=0.1)
            opt.zero_grad()
            perda.backward()
            opt.step()
            sched.step()
            perdas.append(perda.item())
        m = metricas(dados["validacao"].y, prever(modelo, dados["validacao"], device))
        marca = ""
        if m["kappa_ponderado"] > melhor:
            melhor = m["kappa_ponderado"]
            torch.save(modelo.state_dict(), caminho)
            marca = "  *salvo*"
        print(f"época {ep:2d}/{args.epocas}  perda {np.mean(perdas):.4f}  val acc {m['acc'] * 100:.1f}%  "
              f"kappa {m['kappa_ponderado']:.3f}  densa×não {m['acc_densa_vs_nao'] * 100:.1f}%  "
              f"sens.dens4 {m['sens_densidade4'] * 100:.0f}%  ({time.time() - t0:.0f}s){marca}",
              flush=True)

    modelo.load_state_dict(torch.load(caminho, map_location=device))
    res = {"tam": args.tam, "classes": [1, 2, 3, 4], "peso4": args.peso4,
           "validacao": metricas(dados["validacao"].y, prever(modelo, dados["validacao"], device))}
    p_teste = prever(modelo, dados["teste"], device)
    y_teste = np.asarray(dados["teste"].y)
    fonte = partes["teste"].fonte.to_numpy()
    np.savez(AQUI / f"{args.nome}_teste.npz", p=p_teste, y=y_teste, fonte=fonte,
             paciente=partes["teste"].paciente.to_numpy(), chave=partes["teste"].chave.to_numpy())
    for nome, mask in (("teste", slice(None)), ("teste_cbis", fonte == "cbis"), ("teste_cdd", fonte == "cdd_cesm")):
        res[nome] = metricas(y_teste[mask], p_teste[mask])
        print(f"{nome}: " + ", ".join(f"{k} {v:.3f}" for k, v in res[nome].items() if k != "n") + f" (n={res[nome]['n']})")
    print("matriz de confusão do teste (linhas = verdade 1-4, colunas = previsto 1-4):")
    print(confusion_matrix(y_teste, p_teste.argmax(1), labels=[0, 1, 2, 3]))
    json.dump(res, open(AQUI / f"{args.nome}.json", "w"), indent=2)
    print(f"Pesos: {caminho}")


if __name__ == "__main__":
    main()
