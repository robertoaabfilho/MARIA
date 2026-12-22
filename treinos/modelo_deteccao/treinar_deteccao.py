"""
Treina o DETECTOR DE LESÕES do MARIA (Faster R-CNN ResNet-50 FPN v2, torchvision, pré-treino COCO).

Entrada: o que o preparar_deteccao.py gerou (mamografias reduzidas para lado maior 1536 px + caixas).
Uma classe só ("lesão": massa ou calcificação). O tipo e a patologia continuam com os classificadores do maria.py.

Validação: 10% dos pacientes do treino (para escolher a melhor época). O teste oficial do CBIS-DDSM
(pacientes separados) só é usado no final, para o relatório.
Métrica: sensibilidade por lesão com 0,25 / 0,5 / 1 / 2 / 4 falsos positivos por imagem (FROC).
Acerto = caixa prevista com IoU >= 0,2 com a lesão OU centro da caixa prevista dentro da lesão.

Com --com_cdd, junta o CDD-CESM (anotacoes_cdd.csv: mamografia digital, inclui exames NORMAIS sem caixa,
que ensinam o detector a não marcar nada em mama sem lesão). A divisão por paciente do CDD vem do preparo.

Uso:  python3 treinar_deteccao.py [--dados ~/MARIA/dados/preparados/deteccao] [--epocas 24] [--com_cdd] [--nome detector_lesao]
Saída: <nome>.pth e <nome>.json (ao lado deste script). Avaliação detalhada: avaliar_deteccao.py
"""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_iou

AQUI = Path(__file__).resolve().parent
LADO = 1536
NIVEIS_FP = (0.25, 0.5, 1, 2, 4)


def criar_detector(pretreino=True):
    pesos = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1 if pretreino else None
    m = fasterrcnn_resnet50_fpn_v2(weights=pesos, min_size=LADO, max_size=LADO,
                                   box_detections_per_img=20, box_score_thresh=0.01)
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, 2)
    return m


class DadosDeteccao(torch.utils.data.Dataset):
    def __init__(self, anot, pasta_img, treino):
        self.chaves = sorted(anot.chave.unique())
        self.caixas = {k: g[["x0", "y0", "x1", "y1"]].dropna().to_numpy(np.float32) for k, g in anot.groupby("chave")}
        self.imagens = {k: np.asarray(Image.open(pasta_img / f"{k}.png").convert("L")) for k in self.chaves}
        self.treino = treino

    def __len__(self):
        return len(self.chaves)

    def __getitem__(self, i):
        k = self.chaves[i]
        img = torch.from_numpy(self.imagens[k].copy()).float().div_(255.0)
        cx = torch.from_numpy(self.caixas[k].copy()).reshape(-1, 4)
        h, w = img.shape
        if self.treino:
            if random.random() < 0.5:
                img = img.flip(1)
                cx[:, [0, 2]] = w - cx[:, [2, 0]]
            if random.random() < 0.5:
                img = img.flip(0)
                cx[:, [1, 3]] = h - cx[:, [3, 1]]
            g = random.uniform(0.8, 1.25)
            img = (img.clamp(0, 1) ** g * random.uniform(0.9, 1.1)).clamp(0, 1)
        alvo = {"boxes": cx, "labels": torch.ones(len(cx), dtype=torch.int64)}
        return img.unsqueeze(0).expand(3, -1, -1), alvo, k


def juntar(lote):
    return tuple(zip(*lote))


@torch.no_grad()
def prever(modelo, dados, device, lote=4):
    modelo.eval()
    saida = {}
    dl = torch.utils.data.DataLoader(dados, batch_size=lote, collate_fn=juntar, num_workers=4)
    for imgs, _, chaves in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            res = modelo([i.to(device) for i in imgs])
        for k, r in zip(chaves, res):
            saida[k] = (r["boxes"].float().cpu(), r["scores"].float().cpu())
    return saida


def acerto(pred, gt):
    """matriz [n_pred, n_gt] de acertos: IoU >= 0,2 ou centro da previsão dentro da lesão."""
    if len(pred) == 0 or len(gt) == 0:
        return torch.zeros(len(pred), len(gt), dtype=torch.bool)
    iou = box_iou(pred, gt) >= 0.2
    cx, cy = (pred[:, 0] + pred[:, 2]) / 2, (pred[:, 1] + pred[:, 3]) / 2
    dentro = (cx[:, None] >= gt[None, :, 0]) & (cx[:, None] <= gt[None, :, 2]) & \
             (cy[:, None] >= gt[None, :, 1]) & (cy[:, None] <= gt[None, :, 3])
    return iou | dentro


def froc(previsoes, dados):
    """Sensibilidade por lesão em cada nível de FP/imagem, e o limiar de score correspondente."""
    eventos, n_les = [], 0   # (score, é_fp, id_lesão_atingida)
    for k in dados.chaves:
        caixas, scores = previsoes[k]
        gt = torch.from_numpy(dados.caixas[k]).reshape(-1, 4)
        n_base = n_les
        n_les += len(gt)
        a = acerto(caixas, gt)
        for j in range(len(caixas)):
            hits = torch.nonzero(a[j]).flatten().tolist()
            eventos.append((float(scores[j]), not hits, [n_base + h for h in hits]))
    eventos.sort(key=lambda e: -e[0])
    n_img = len(dados.chaves)
    res, detectadas, fps, i = {}, set(), 0, 0
    for nivel in NIVEIS_FP:
        limite = nivel * n_img
        while i < len(eventos) and (fps + eventos[i][1]) <= limite:
            _, fp, hits = eventos[i]
            fps += fp
            detectadas.update(hits)
            i += 1
        limiar = eventos[i - 1][0] if i else 1.0
        res[nivel] = (len(detectadas) / max(1, n_les), limiar)
    return res, n_les


def texto_froc(res):
    return "  ".join(f"{n}FP:{s * 100:.1f}%" for n, (s, _) in res.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dados", default=os.path.expanduser("~/MARIA/dados/preparados/deteccao"))
    ap.add_argument("--epocas", type=int, default=24)
    ap.add_argument("--lote", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--semente", type=int, default=42)
    ap.add_argument("--limite_imagens", type=int, default=0, help="só para teste rápido")
    ap.add_argument("--com_cdd", action="store_true", help="junta o CDD-CESM (com exames normais) ao treino")
    ap.add_argument("--nome", default="detector_lesao", help="nome dos arquivos de saída (.pth/.json)")
    args = ap.parse_args()
    random.seed(args.semente); np.random.seed(args.semente); torch.manual_seed(args.semente)

    pasta = Path(args.dados)
    anot = pd.read_csv(pasta / "anotacoes.csv").assign(fonte="cbis")
    anot["paciente"] = anot.chave.str.extract(r"P_(\d+)_")[0]
    if args.com_cdd:
        cdd = pd.read_csv(pasta / "anotacoes_cdd.csv")
        cdd["paciente"] = "CDD" + cdd.paciente_cdd.astype(str)
        anot = pd.concat([anot, cdd], ignore_index=True)
    treino_total = anot[anot.divisao == "treino"]
    pacientes = sorted(treino_total.paciente.unique())
    random.Random(args.semente).shuffle(pacientes)
    pac_val = set(pacientes[: len(pacientes) // 10])
    partes = {"treino": treino_total[~treino_total.paciente.isin(pac_val)],
              "validacao": treino_total[treino_total.paciente.isin(pac_val)],
              "teste": anot[anot.divisao == "teste"]}
    if args.limite_imagens:
        partes = {n: d[d.chave.isin(sorted(d.chave.unique())[: args.limite_imagens])] for n, d in partes.items()}
    dados = {n: DadosDeteccao(d, pasta / "imagens", n == "treino") for n, d in partes.items()}
    for n, d in dados.items():
        print(f"{n}: {len(d)} imagens, {sum(len(c) for c in d.caixas.values())} lesões", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modelo = criar_detector().to(device)
    params = [p for p in modelo.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    dl = torch.utils.data.DataLoader(dados["treino"], batch_size=args.lote, shuffle=True, collate_fn=juntar,
                                     num_workers=6, drop_last=True)
    passos = args.epocas * len(dl)
    aquec = min(500, len(dl))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / aquec if s < aquec else 0.5 * (1 + math.cos(math.pi * (s - aquec) / max(1, passos - aquec))))

    caminho_pesos = AQUI / f"{args.nome}.pth"
    melhor = -1.0
    for ep in range(1, args.epocas + 1):
        modelo.train()
        t0, perdas = time.time(), []
        for imgs, alvos, _ in dl:
            imgs = [i.to(device) for i in imgs]
            alvos = [{k: v.to(device) for k, v in a.items()} for a in alvos]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                perda = sum(modelo(imgs, alvos).values())
            opt.zero_grad()
            perda.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            opt.step()
            sched.step()
            perdas.append(perda.item())
        res, _ = froc(prever(modelo, dados["validacao"], device), dados["validacao"])
        chave_sel = np.mean([res[n][0] for n in (0.5, 1, 2)])
        marca = ""
        if chave_sel > melhor:
            melhor = chave_sel
            torch.save(modelo.state_dict(), caminho_pesos)
            marca = "  *salvo*"
        print(f"época {ep:2d}/{args.epocas}  perda {np.mean(perdas):.4f}  val {texto_froc(res)}  "
              f"({time.time() - t0:.0f}s){marca}", flush=True)

    modelo.load_state_dict(torch.load(caminho_pesos, map_location=device))
    res_val, _ = froc(prever(modelo, dados["validacao"], device), dados["validacao"])
    prev_teste = prever(modelo, dados["teste"], device)
    res_teste, n_les = froc(prev_teste, dados["teste"])
    print("\n=== Melhor época ===")
    print(f"validação : {texto_froc(res_val)}")
    print(f"TESTE ({len(dados['teste'])} imagens, {n_les} lesões): {texto_froc(res_teste)}")

    # sensibilidade no teste por tipo de lesão, no ponto de operação de 1 FP/imagem (limiar da validação)
    limiar = res_val[1][1]
    ta = partes["teste"].dropna(subset=["x0"])
    por_tipo = {}
    for tipo, g in ta.groupby("tipo"):
        ok = 0
        for r in g.itertuples():
            cx, sc = prev_teste[r.chave]
            cx = cx[sc >= limiar]
            ok += bool(acerto(cx, torch.tensor([[r.x0, r.y0, r.x1, r.y1]])).any())
        por_tipo[tipo] = ok / len(g)
    fp_img = np.mean([int((~acerto(cx[sc >= limiar], torch.from_numpy(dados["teste"].caixas[k]).reshape(-1, 4)).any(1)).sum())
                      for k, (cx, sc) in prev_teste.items()])
    print(f"Ponto de operação (limiar {limiar:.3f}, 1 FP/img na validação): teste "
          + ", ".join(f"{t} {s * 100:.1f}%" for t, s in por_tipo.items()) + f"  | FP/img no teste {fp_img:.2f}")

    json.dump({"lado": LADO, "limiar": limiar, "classes": ["fundo", "lesao"],
               "froc_validacao": {str(k): v[0] for k, v in res_val.items()},
               "froc_teste": {str(k): v[0] for k, v in res_teste.items()},
               "limiar_por_fp_validacao": {str(k): v[1] for k, v in res_val.items()},
               "sensibilidade_teste_por_tipo": por_tipo, "fp_por_imagem_teste": fp_img},
              open(AQUI / f"{args.nome}.json", "w"), indent=2, ensure_ascii=False)
    print(f"Pesos: {caminho_pesos}")


if __name__ == "__main__":
    main()
