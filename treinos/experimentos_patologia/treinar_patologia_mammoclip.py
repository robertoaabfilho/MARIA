"""
================================================================================
 MARIA — patologia com encoder do Mammo-CLIP (EfficientNet B2/B5) no CBIS-DDSM
================================================================================
Mesmo protocolo do treinar_patologia_v2.py, para a comparação ser justa:
  - mesmos recortes de treino (fallbacks excluídos), mesmo pré-processamento (percentil 1-99,
    letterbox com escala preservada, tela S x S) e MESMO cache de imagens;
  - mesmas 5 dobras por paciente (GroupKFold sobre o mesmo conjunto -> as mesmas dobras do v2);
  - época final fixa, EMA, TTA, métricas out-of-fold. O teste oficial NÃO é usado aqui.

O que muda: o encoder de imagem é o do Mammo-CLIP (pré-treinado em mamografias), no lugar da ResNet-50
do ImageNet. O CBIS-DDSM entra no AJUSTE FINO (rótulos benigno/maligno + achado auxiliar). Não dá para
refazer o pré-treino contrastivo, porque o CBIS-DDSM não tem laudos em texto.

Normalização dos dados (o que é feito aqui):
  1. DICOM -> cinza com VOI LUT/MONOCHROME1 e percentis 1-99 -> 8 bits (igual ao v2);
  2. recorte sobre tela preta, escala fixa (não deforma a lesão);
  3. 1 canal replicado em 3 e normalização com média/desvio do ImageNet (--norm imagenet, padrão).
     O artigo do Mammo-CLIP não especifica a normalização de entrada; se o inspetor mostrar outra
     no `config` do checkpoint, use --norm zero_um (só divide por 255).
  (O recorte "tira o fundo" do Mammo-CLIP — pixels < 40 viram 0 e linhas/colunas constantes saem —
   só faz sentido para mamografia INTEIRA; recortes de lesão já não têm fundo para remover.)

Passos:
    1) baixe o .tar (b2 ou b5) do Hugging Face `shawn24/Mammo-CLIP` em outro computador e copie
    2) python3 inspecionar_mammoclip.py b2-....tar      (confere se os pesos casam)
    3) SONDA LINEAR (rápida, encoder congelado — o teste mais barato):
         python3 treinar_patologia_mammoclip.py --pesos b2-....tar --variante b2 --modo sonda
    4) AJUSTE FINO (encoder liberado depois de 2 épocas congeladas):
         nohup python3 treinar_patologia_mammoclip.py --pesos b2-....tar --variante b2 --modo ajuste \\
               > treino_mammoclip.log 2>&1 &
================================================================================
"""

import argparse
import copy
import csv
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader
from tqdm import tqdm
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode

PASTA_SCRIPT = Path(__file__).resolve().parent
for cand in (PASTA_SCRIPT / "modelo", PASTA_SCRIPT):
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

import maria_v2_nucleo as nucleo  # noqa: E402
import mammoclip_util as U  # noqa: E402
import treinar_patologia_v2 as v2  # noqa: E402  (reaproveita dados, aumento e predição)
from treinar_maria_cbis_ddsm import (  # noqa: E402
    CFG, escolher_arquivo_da_serie, numero_paciente_real, set_seed,
)


# -----------------------------------------------------------------------------
# Aumento de dados (só no treino). Níveis:
#   base  = o do v2 (flip, rotação ±15°, translação 4%, escala 0,92-1,08, brilho e gama ±15%)
#   forte = geometria mais ampla (rotação ±20°, translação 8%, escala 0,85-1,15, cisalhamento ±10°),
#           deformação elástica leve, contraste/brilho/gama ±20%, ruído, desfoque e apagamento de retalho.
# A escala varia pouco de propósito: o tamanho real da lesão é informação clínica útil.
# -----------------------------------------------------------------------------

def aumentar_forte(img):
    """img: tensor 1 x S x S em [0, 1]."""
    S = img.shape[-1]
    if random.random() < 0.5:
        img = TF.hflip(img)
    if random.random() < 0.5:
        img = TF.vflip(img)
    img = TF.affine(
        img, angle=random.uniform(-20, 20),
        translate=[int(random.uniform(-0.08, 0.08) * S), int(random.uniform(-0.08, 0.08) * S)],
        scale=random.uniform(0.85, 1.15), shear=[random.uniform(-10, 10), 0.0],
        interpolation=InterpolationMode.BILINEAR, fill=[0.0],
    )
    if random.random() < 0.3:
        img = T.ElasticTransform(alpha=20.0, sigma=5.0)(img)
    m = float(img.mean())
    img = ((img - m) * random.uniform(0.8, 1.2) + m).clamp(0, 1)          # contraste
    img = (img * random.uniform(0.8, 1.2)).clamp(0, 1)                   # brilho
    img = img.pow(random.uniform(0.8, 1.2))                              # gama
    if random.random() < 0.3:
        img = (img + torch.randn_like(img) * random.uniform(0.0, 0.03)).clamp(0, 1)
    if random.random() < 0.2:
        img = TF.gaussian_blur(img, kernel_size=[3, 3], sigma=[random.uniform(0.3, 1.0)] * 2)
    if random.random() < 0.25:                                           # apaga um retalho (0 = fundo)
        area = random.uniform(0.02, 0.08) * S * S
        h = int(min(S, max(4, (area * random.uniform(0.5, 2.0)) ** 0.5)))
        w = int(min(S, max(4, area / h)))
        y0, x0 = random.randint(0, S - h), random.randint(0, S - w)
        img = img.clone()
        img[:, y0:y0 + h, x0:x0 + w] = 0.0
    return img


class DSAug(Dataset):
    def __init__(self, X, y_pat, y_ach, nivel):
        self.X, self.y_pat, self.y_ach, self.nivel = X, y_pat, y_ach, nivel

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        img = torch.from_numpy(self.X[i]).float().div_(255.0).unsqueeze(0)
        img = aumentar_forte(img) if self.nivel == "forte" else v2.aumentar(img)
        return img, int(self.y_pat[i]), int(self.y_ach[i])


def _ce_ach(crit, s, y):
    """Entropia cruzada do achado; rótulo -100 (desconhecido, ex.: EMBED) é ignorado."""
    return crit(s, y) if bool((y >= 0).any()) else s.sum() * 0.0


class ClassificadorMammoCLIP(nn.Module):
    """Encoder do Mammo-CLIP + cabeça de patologia (+ cabeça de achado auxiliar). Devolve (pat, achado)."""

    def __init__(self, encoder, dropout=0.3):
        super().__init__()
        self.encoder = encoder
        n = encoder.num_features
        self.dropout = nn.Dropout(dropout)
        self.fc_patologia = nn.Linear(n, 2)
        self.fc_achado = nn.Linear(n, 2)
        self.congelado = False

    def definir_congelado(self, congelar):
        self.congelado = congelar
        for p in self.encoder.parameters():
            p.requires_grad_(not congelar)

    def forward(self, x):
        if self.congelado:
            with torch.no_grad():
                f = self.encoder(x)
        else:
            f = self.encoder(x)
        f = self.dropout(f)
        return self.fc_patologia(f), self.fc_achado(f)

    def train(self, modo=True):
        super().train(modo)
        if self.congelado:       # encoder congelado: BatchNorm não pode mudar as estatísticas
            self.encoder.eval()
        return self


def criar_modelo(args, device, com_pesos=True):
    if com_pesos:
        enc = U.carregar_encoder_ep(args.pesos, args.variante)
        print(f"   encoder: efficientnet-{args.variante} com pesos do Mammo-CLIP ({enc.num_features} características)")
    else:
        enc = U.criar_encoder_ep(args.variante)
    m = ClassificadorMammoCLIP(enc, dropout=args.dropout).to(device)
    return m.to(memory_format=torch.channels_last)


def treinar_dobra(tr, va, args, device, rotulo):
    modelo = criar_modelo(args, device)
    epocas_cong = args.epocas if args.modo == "sonda" else args.epocas_congeladas
    modelo.definir_congelado(epocas_cong > 0)

    ema = copy.deepcopy(modelo).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    contagem = np.bincount(tr["y_pat"], minlength=2).astype(float)
    pesos = torch.tensor(len(tr["y_pat"]) / (2.0 * np.maximum(contagem, 1)), dtype=torch.float32, device=device)
    crit_pat = nn.CrossEntropyLoss(weight=pesos, label_smoothing=args.suavizacao)
    crit_ach = nn.CrossEntropyLoss(label_smoothing=args.suavizacao)

    cabecas = list(modelo.fc_patologia.parameters()) + list(modelo.fc_achado.parameters())
    otim = torch.optim.AdamW(
        [{"params": modelo.encoder.parameters(), "lr": args.lr_encoder},
         {"params": cabecas, "lr": args.lr_cabeca}],
        weight_decay=args.weight_decay,
    )
    loader = DataLoader(DSAug(tr["X"], tr["y_pat"], tr["y_ach"], args.aug), batch_size=args.batch_size,
                        shuffle=True, num_workers=CFG.num_workers, drop_last=True, pin_memory=True)
    passos_total = args.epocas * len(loader)
    aquecimento = max(1, len(loader))

    def fator_lr(passo):
        if passo < aquecimento:
            return (passo + 1) / aquecimento
        t = (passo - aquecimento) / max(1, passos_total - aquecimento)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * t))

    sched = torch.optim.lr_scheduler.LambdaLR(otim, fator_lr)
    usar_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=usar_amp)

    passo = 0
    for epoca in range(1, args.epocas + 1):
        if args.modo == "ajuste" and modelo.congelado and epoca > epocas_cong:
            modelo.definir_congelado(False)
            print(f"   {rotulo}: encoder liberado a partir da época {epoca}")
        modelo.train()
        soma, n = 0.0, 0
        for x, y_pat, y_ach in tqdm(loader, desc=f"{rotulo} época {epoca}/{args.epocas}", leave=False):
            x = v2.para_rede(x, device)
            if args.norm == "zero_um":
                x = x * v2.DESVIO.to(device) + v2.MEDIA.to(device)   # desfaz a normalização do v2
            y_pat, y_ach = y_pat.to(device), y_ach.to(device)
            usar_mix = args.mixup > 0 and random.random() < 0.5
            if usar_mix:   # mixup: mistura pares de imagens e dos seus rótulos (regulariza o ajuste)
                lam = float(np.random.beta(args.mixup, args.mixup))
                perm = torch.randperm(x.size(0), device=device)
                x = lam * x + (1 - lam) * x[perm]
            otim.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=usar_amp):
                s_pat, s_ach = modelo(x)
                if usar_mix:
                    perda = lam * crit_pat(s_pat.float(), y_pat) + (1 - lam) * crit_pat(s_pat.float(), y_pat[perm])
                else:
                    perda = crit_pat(s_pat.float(), y_pat)
                if args.peso_achado > 0:
                    if usar_mix:
                        perda_a = lam * _ce_ach(crit_ach, s_ach.float(), y_ach) + (1 - lam) * _ce_ach(crit_ach, s_ach.float(), y_ach[perm])
                    else:
                        perda_a = _ce_ach(crit_ach, s_ach.float(), y_ach)
                    perda = perda + args.peso_achado * perda_a
            scaler.scale(perda).backward()
            scaler.unscale_(otim)
            torch.nn.utils.clip_grad_norm_([p for p in modelo.parameters() if p.requires_grad], 1.0)
            scaler.step(otim)
            scaler.update()
            sched.step()
            passo += 1
            with torch.no_grad():
                d = min(args.ema, (1 + passo) / (10 + passo))
                for pe, pm in zip(ema.parameters(), modelo.parameters()):
                    pe.mul_(d).add_(pm.detach(), alpha=1 - d)
                for be, bm in zip(ema.buffers(), modelo.buffers()):
                    be.copy_(bm)
            soma += float(perda.detach()) * len(x)
            n += len(x)

        p_val = prever_norm(ema, va["X"], device, args.norm, tta=False)
        m = nucleo.metricas_binarias(va["y_pat"], p_val)
        print(f"   {rotulo} época {epoca:>2}: perda treino {soma / max(n, 1):.3f} | "
              f"validação (EMA): acc {m['acc']*100:5.1f}%  AUC {m['auc']:.3f}  "
              f"sens {m['sens']*100:5.1f}%  espec {m['espec']*100:5.1f}%")
    return ema


@torch.no_grad()
def prever_norm(modelo, X, device, norm, tta, batch=32):
    """Mesma predição do v2, com a opção de normalização [0,1] em vez de ImageNet."""
    if norm == "imagenet":
        return v2.prever(modelo, X, device, tta, batch)

    class Embrulho(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            x = x * v2.DESVIO.to(x.device) + v2.MEDIA.to(x.device)
            return self.m(x)

    return v2.prever(Embrulho(modelo).eval(), X, device, tta, batch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pesos", required=True, help="arquivo .tar do Mammo-CLIP (b2 ou b5)")
    ap.add_argument("--variante", choices=["b2", "b5"], default="b2")
    ap.add_argument("--modo", choices=["sonda", "ajuste"], default="ajuste",
                    help="sonda = encoder congelado (só a cabeça treina); ajuste = encoder liberado")
    ap.add_argument("--epocas_congeladas", type=int, default=2, help="(ajuste) épocas iniciais com encoder congelado")
    ap.add_argument("--norm", choices=["imagenet", "zero_um"], default="imagenet")
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--retomar", action="store_true")
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--epocas", type=int, default=None, help="padrão: 8 (sonda) ou 15 (ajuste)")
    ap.add_argument("--tamanho", type=int, default=384)
    ap.add_argument("--escala", type=float, default=0.75)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr_encoder", type=float, default=5e-5)
    ap.add_argument("--lr_cabeca", type=float, default=5e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--suavizacao", type=float, default=0.1)
    ap.add_argument("--ema", type=float, default=0.998)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--peso_achado", type=float, default=0.2)
    ap.add_argument("--aug", choices=["base", "forte"], default="base", help="nível de aumento de dados no treino")
    ap.add_argument("--mixup", type=float, default=0.0, help="alfa do mixup (0 = desligado; ex.: 0.4)")
    ap.add_argument("--pasta_cache", default=str(PASTA_SCRIPT / "kfold_v2"),
                    help="onde está (ou será criado) o cache de imagens; use a do v2 para reaproveitar")
    ap.add_argument("--pasta_saida", default=None)
    ap.add_argument("--dados_npz", default=None,
                    help="usa este conjunto pronto (ex.: contexto_treino_512_0.30.npz do gerar_contexto.py) em vez dos recortes")
    ap.add_argument("--treino_extra", default=None,
                    help="npz (mesmo tamanho de imagem) ACRESCENTADO ao treino de todas as dobras e nunca validado (ex.: EMBED)")
    ap.add_argument("--folds_de", default=None,
                    help="oof.csv de outro treino: reaproveita EXATAMENTE as mesmas dobras (comparação pareada)")
    args = ap.parse_args()

    if args.epocas is None:
        args.epocas = 8 if args.modo == "sonda" else 15
    if args.rapido:
        args.epocas, args.tamanho, args.batch_size, args.epocas_congeladas = 1, 224, 8, 0
    nome = f"kfold_mammoclip_{args.variante}_{args.modo}" + ("_rapido" if args.rapido else "")
    saida = Path(args.pasta_saida or PASTA_SCRIPT / nome)
    saida.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.pasta_cache)
    cache_dir.mkdir(parents=True, exist_ok=True)

    set_seed(CFG.semente)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  {device} | Mammo-CLIP {args.variante} | modo {args.modo} | tela {args.tamanho}px | "
          f"épocas {args.epocas} | norm {args.norm}")

    if args.dados_npz:
        z = np.load(args.dados_npz, allow_pickle=True)
        dados = {k_: z[k_] for k_ in z.files}
        print(f"📂 Conjunto pronto: {Path(args.dados_npz).name} | {len(dados['y_pat'])} lesões | "
              f"imagens {dados['X'].shape[1]}x{dados['X'].shape[2]}")
    else:
        lista, desc = nucleo.listar_recortes(CFG.raiz_base, CFG.subsets_treino, CFG.pastas_patologia,
                                             escolher_arquivo_da_serie, numero_paciente_real, False)
        if args.rapido:
            lista = random.Random(CFG.semente).sample(lista, min(240, len(lista)))
        print(f"📂 Pool de treino: {len(lista)} recortes (descartadas {desc} séries por fallback).")
        dados = v2.construir_dados(lista, args.tamanho, args.escala,
                                   cache_dir / f"cache_treino_{args.tamanho}_{len(lista)}.npz")
    d = v2.filtrar(dados, dados["ok"])

    n = len(d["y_pat"])
    oof = np.full(n, np.nan)
    dobra_de = np.zeros(n, dtype=int)
    if args.folds_de:   # mesmas dobras de outro treino (as imagens que ele não tem ficam de fora)
        with open(args.folds_de, newline="", encoding="utf-8") as f_:
            mapa = {l_["caminho"]: int(l_["dobra"]) for l_ in csv.DictReader(f_)}
        dob = np.array([mapa.get(str(c_), 0) for c_ in d["caminhos"]])
        print(f"   dobras reaproveitadas de {Path(args.folds_de).name}: {int((dob > 0).sum())} de {n} imagens usadas")
        divisoes = [(np.where((dob != k_) & (dob > 0))[0], np.where(dob == k_)[0]) for k_ in range(1, args.n_folds + 1)]
    else:
        divisoes = list(GroupKFold(n_splits=args.n_folds).split(np.arange(n), groups=d["pac"]))
    extra = None
    if args.treino_extra:
        z = np.load(args.treino_extra, allow_pickle=True)
        extra = {k_: z[k_] for k_ in ("X", "y_pat", "y_ach", "pac")}
        if extra["X"].shape[1:] != d["X"].shape[1:]:
            raise SystemExit(f"❌ --treino_extra tem imagens {extra['X'].shape[1:]} e o conjunto principal {d['X'].shape[1:]}.")
        print(f"➕ Treino extra: {len(extra['y_pat'])} imagens ({int(extra['y_pat'].sum())} malignas) em TODAS as dobras (só treino).")
    for k, (idx_tr, idx_va) in enumerate(divisoes, start=1):
        if args.rapido and k > 1:
            break
        tr, va = v2.filtrar(d, idx_tr), v2.filtrar(d, idx_va)
        if extra is not None:
            tr = {k_: np.concatenate([tr[k_], extra[k_]]) for k_ in ("X", "y_pat", "y_ach", "pac")}
        comuns = set(tr["pac"].tolist()) & set(va["pac"].tolist())
        print(f"\n{'=' * 80}\n DOBRA {k}/{args.n_folds}: {len(tr['y_pat'])} treino / {len(idx_va)} validação | "
              f"pacientes {len(set(tr['pac'].tolist()))}/{len(set(va['pac'].tolist()))} | em comum: {len(comuns)}\n{'=' * 80}")
        t0 = time.time()
        caminho_modelo = saida / f"modelo_dobra_{k}.pth"
        if args.retomar and caminho_modelo.exists():
            ema = criar_modelo(args, device, com_pesos=False)
            ema.load_state_dict(torch.load(caminho_modelo, map_location=device))
            print(f"   ↪ dobra {k}: modelo já treinado, carregado")
        else:
            ema = treinar_dobra(tr, va, args, device, f"dobra {k}")
            torch.save(ema.state_dict(), caminho_modelo)
        oof[idx_va] = prever_norm(ema, va["X"], device, args.norm, tta=True)
        dobra_de[idx_va] = k
        m = nucleo.metricas_binarias(va["y_pat"], oof[idx_va])
        print(f"   ✔ dobra {k} (TTA, EMA final): acc {m['acc']*100:.1f}% AUC {m['auc']:.3f} "
              f"sens {m['sens']*100:.1f}% espec {m['espec']*100:.1f}% | {(time.time() - t0) / 60:.1f} min")

    feitos = ~np.isnan(oof)
    with open(saida / "oof.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dobra", "paciente", "caminho", "y_patologia", "y_achado", "p_maligno", "area_px"])
        for i in np.where(feitos)[0]:
            w.writerow([dobra_de[i], d["pac"][i], d["caminhos"][i], d["y_pat"][i], d["y_ach"][i],
                        f"{oof[i]:.5f}", int(d["area"][i])])
    nucleo.relatorio(d["y_pat"][feitos], oof[feitos], d["y_ach"][feitos], d["area"][feitos],
                     dobras=dobra_de[feitos],
                     titulo=f"MAMMO-CLIP {args.variante} ({args.modo}) — OUT-OF-FOLD (patologia, TTA)")
    print("Referências (mesmas dobras):")
    print("   ResNet-50 atual (K-fold corrigido): acc 74,1% | AUC 0,803 | sens 68,2% | espec 78,3%")
    print("   MARIA v2 (ResNet-50, 384 px):       acc 73,9% | AUC 0,814 | sens 67,4% | espec 78,4%")
    print("Critério para adotar: AUC >= 0,834 (+0,02 sobre o v2) e acurácia >= 75,0%,")
    print("melhorando em >= 4 das 5 dobras, sem piorar a sensibilidade nos recortes pequenos (46,6%).")


if __name__ == "__main__":
    main()
