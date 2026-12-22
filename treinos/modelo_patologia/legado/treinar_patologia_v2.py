"""
================================================================================
 MARIA v2 — MODELO DE PATOLOGIA (benigno x maligno) com K-fold + ensemble
================================================================================
O que muda em relação ao modelo atual (cada item atende a um problema medido):
  1. ESCALA PRESERVADA: recortes reduzidos pelo mesmo fator e centralizados em
     uma tela 384x384 (antes: todo recorte esticado a 224x224). Corrige a perda
     de detalhe nos recortes grandes (AUC caía de 0,85 para 0,72 com o tamanho).
  2. NORMALIZAÇÃO POR PERCENTIS (1-99%) em vez de min-max.
  3. SÓ RECORTES DE VERDADE: séries escolhidas por "fallback" (arquivo de maior
     resolução sem descrição de recorte; 246 no teste, 0 no treino) são
     descartadas, pois podem ser máscaras ou mamografias inteiras.
  4. RECEITA ESTÁVEL: label smoothing, aquecimento + decaimento cosseno, taxa
     de aprendizado menor no backbone, EMA dos pesos, AMP, corte de gradiente.
  5. SEM ESCOLHA DE ÉPOCA PELO PICO: treina um número FIXO de épocas e usa os
     pesos EMA finais (a validação só monitora). Remove o viés de "melhor época".
  6. ENSEMBLE: os 5 modelos das dobras, com TTA de 5 vistas, formam o modelo
     final. As predições out-of-fold dão AUC, sensibilidade e especificidade
     honestas (comparáveis ao baseline: acc 74,1% / AUC 0,803).
  A tarefa de achado entra só como auxiliar (peso --peso_achado; 0 desliga).

Uso (na pasta do projeto, ex.: ~/MARIA/MARIA.3):
  # 0) teste rápido do pipeline (1-2 min): confirma que tudo roda
  python3 treinar_patologia_v2.py --rapido

  # 1) K-fold completo (gera kfold_v2/ e oof_v2.csv). Se for interrompido,
  #    repita o mesmo comando com --retomar para continuar de onde parou.
  python3 treinar_patologia_v2.py 2>&1 | tee treino_v2.log

  # 2) teste oficial, UMA ÚNICA VEZ, só depois de decidir tudo pelo K-fold
  python3 treinar_patologia_v2.py --avaliar_teste 2>&1 | tee teste_v2.log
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
import torchvision.transforms.functional as TF
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

PASTA_SCRIPT = Path(__file__).resolve().parent
for cand in (PASTA_SCRIPT / "modelo", PASTA_SCRIPT):
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from treinar_maria_cbis_ddsm import (  # noqa: E402
    CFG, MultiTaskResNet50, escolher_arquivo_da_serie, numero_paciente_real, set_seed,
)
import maria_v2_nucleo as nucleo  # noqa: E402

MEDIA = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
DESVIO = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# -----------------------------------------------------------------------------
# Dados: pré-processa UMA vez e guarda em cache (.npz)
# -----------------------------------------------------------------------------

def construir_dados(lista, tamanho, escala, cache):
    cache = Path(cache)
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if z["caminhos"].tolist() == [e[0] for e in lista]:
            print(f"   (cache carregado: {cache.name})")
            return {k: z[k] for k in z.files}
        print("   (cache desatualizado, refazendo)")
    X = np.zeros((len(lista), tamanho, tamanho), dtype=np.uint8)
    area = np.zeros(len(lista), dtype=np.float64)
    fator = np.zeros(len(lista), dtype=np.float32)
    ok = np.ones(len(lista), dtype=bool)
    for i, (caminho, *_r) in enumerate(tqdm(lista, desc="Pré-processando DICOM")):
        try:
            g = nucleo.ler_dicom_cinza(caminho)
            X[i], fator[i] = nucleo.montar_tela(g, tamanho, escala)
            area[i] = g.shape[0] * g.shape[1]
        except Exception as e:
            ok[i] = False
            print(f"   ⚠️  falha em {caminho}: {e}")
    dados = {
        "X": X, "area": area, "fator": fator, "ok": ok,
        "y_pat": np.array([e[1] for e in lista]), "y_ach": np.array([e[2] for e in lista]),
        "pac": np.array([e[3] for e in lista]), "caminhos": np.array([e[0] for e in lista]),
    }
    np.savez_compressed(cache, **dados)
    return dados


def filtrar(dados, idx):
    return {k: v[idx] for k, v in dados.items()}


class DS(Dataset):
    def __init__(self, X, y_pat, y_ach, treino):
        self.X, self.y_pat, self.y_ach, self.treino = X, y_pat, y_ach, treino

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        img = torch.from_numpy(self.X[i]).float().div_(255.0).unsqueeze(0)  # 1 x S x S
        if self.treino:
            img = aumentar(img)
        return img, int(self.y_pat[i]), int(self.y_ach[i])


def aumentar(img):
    """Aumento leve: preserva a escala (zoom só de ±8%) e a borda da lesão."""
    S = img.shape[-1]
    if random.random() < 0.5:
        img = TF.hflip(img)
    if random.random() < 0.5:
        img = TF.vflip(img)
    img = TF.affine(
        img, angle=random.uniform(-15, 15),
        translate=[int(random.uniform(-0.04, 0.04) * S), int(random.uniform(-0.04, 0.04) * S)],
        scale=random.uniform(0.92, 1.08), shear=[0.0, 0.0],
        interpolation=InterpolationMode.BILINEAR, fill=[0.0],
    )
    img = (img * random.uniform(0.85, 1.15)).clamp(0, 1)
    img = img.pow(random.uniform(0.85, 1.15))
    return img


def para_rede(x, device):
    x = x.to(device, non_blocking=True).repeat(1, 3, 1, 1)
    x = (x - MEDIA.to(device)) / DESVIO.to(device)
    return x.contiguous(memory_format=torch.channels_last)


# -----------------------------------------------------------------------------
# Predição com TTA
# -----------------------------------------------------------------------------

@torch.no_grad()
def prever(modelo, X, device, tta, batch=32):
    modelo.eval()
    probs = []
    for i in range(0, len(X), batch):
        x = torch.from_numpy(X[i:i + batch]).float().div_(255.0).unsqueeze(1)
        vistas = [x]
        if tta:
            vistas += [TF.hflip(x), TF.vflip(x),
                       TF.rotate(x, 10, interpolation=InterpolationMode.BILINEAR),
                       TF.rotate(x, -10, interpolation=InterpolationMode.BILINEAR)]
        acum = 0
        for v in vistas:
            saida, _ = modelo(para_rede(v, device))
            acum = acum + F.softmax(saida.float(), dim=1)[:, 1]
        probs.append((acum / len(vistas)).cpu().numpy())
    return np.concatenate(probs)


# -----------------------------------------------------------------------------
# Treino de uma dobra
# -----------------------------------------------------------------------------

def treinar_dobra(tr, va, args, device, rotulo):
    modelo = MultiTaskResNet50(pesos_imagenet=True, dropout=args.dropout).to(device)
    modelo = modelo.to(memory_format=torch.channels_last)
    ema = copy.deepcopy(modelo).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    contagem = np.bincount(tr["y_pat"], minlength=2).astype(float)
    pesos = torch.tensor(len(tr["y_pat"]) / (2.0 * np.maximum(contagem, 1)), dtype=torch.float32, device=device)
    crit_pat = nn.CrossEntropyLoss(weight=pesos, label_smoothing=args.suavizacao)
    crit_ach = nn.CrossEntropyLoss(label_smoothing=args.suavizacao)

    cabecas = list(modelo.fc_patologia.parameters()) + list(modelo.fc_achado.parameters())
    otim = torch.optim.AdamW(
        [{"params": modelo.resnet.parameters(), "lr": args.lr_backbone},
         {"params": cabecas, "lr": args.lr_cabeca}],
        weight_decay=args.weight_decay,
    )
    loader = DataLoader(DS(tr["X"], tr["y_pat"], tr["y_ach"], True), batch_size=args.batch_size,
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
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=usar_amp)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=usar_amp)

    passo = 0
    for epoca in range(1, args.epocas + 1):
        modelo.train()
        perda_media, n = 0.0, 0
        for x, y_pat, y_ach in tqdm(loader, desc=f"{rotulo} época {epoca}/{args.epocas}", leave=False):
            x = para_rede(x, device)
            y_pat, y_ach = y_pat.to(device), y_ach.to(device)
            otim.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=usar_amp):
                s_pat, s_ach = modelo(x)
                perda = crit_pat(s_pat.float(), y_pat)
                if args.peso_achado > 0:
                    perda = perda + args.peso_achado * crit_ach(s_ach.float(), y_ach)
            scaler.scale(perda).backward()
            scaler.unscale_(otim)
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            scaler.step(otim)
            scaler.update()
            sched.step()
            passo += 1
            with torch.no_grad():  # EMA dos pesos (e cópia dos buffers do BatchNorm)
                d = min(args.ema, (1 + passo) / (10 + passo))
                for pe, pm in zip(ema.parameters(), modelo.parameters()):
                    pe.mul_(d).add_(pm.detach(), alpha=1 - d)
                for be, bm in zip(ema.buffers(), modelo.buffers()):
                    be.copy_(bm)
            perda_media += float(perda.detach()) * len(x)
            n += len(x)

        p_val = prever(ema, va["X"], device, tta=False)
        m = nucleo.metricas_binarias(va["y_pat"], p_val)
        print(f"   {rotulo} época {epoca:>2}: perda treino {perda_media / max(n, 1):.3f} | "
              f"validação (EMA): acc {m['acc']*100:5.1f}%  AUC {m['auc']:.3f}  "
              f"sens {m['sens']*100:5.1f}%  espec {m['espec']*100:5.1f}%")
    return ema


# -----------------------------------------------------------------------------
# Principal
# -----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--avaliar_teste", action="store_true", help="avalia o ensemble no teste oficial (uma única vez)")
    ap.add_argument("--rapido", action="store_true", help="teste de fumaça: poucas imagens, 1 época, 1 dobra, 224 px")
    ap.add_argument("--incluir_fallback", action="store_true", help="inclui séries escolhidas por fallback (não recomendado)")
    ap.add_argument("--retomar", action="store_true", help="pula as dobras cujo modelo já foi salvo (continua um treino interrompido)")
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--epocas", type=int, default=20)
    ap.add_argument("--tamanho", type=int, default=384)
    ap.add_argument("--escala", type=float, default=0.75)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr_backbone", type=float, default=8e-5)
    ap.add_argument("--lr_cabeca", type=float, default=8e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--suavizacao", type=float, default=0.1)
    ap.add_argument("--ema", type=float, default=0.998)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--peso_achado", type=float, default=0.2)
    ap.add_argument("--pasta_saida", default=str(PASTA_SCRIPT / "kfold_v2"))
    args = ap.parse_args()

    if args.rapido:
        args.epocas, args.tamanho, args.batch_size = 1, 224, 8
        args.pasta_saida = str(PASTA_SCRIPT / "kfold_v2_rapido")
    saida = Path(args.pasta_saida)
    saida.mkdir(parents=True, exist_ok=True)

    set_seed(CFG.semente)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Dispositivo: {device} | tela {args.tamanho}px | escala {args.escala} | épocas {args.epocas}")

    # ------------------------------------------------------------------ TESTE
    if args.avaliar_teste:
        lista, desc = nucleo.listar_recortes(CFG.raiz_base, CFG.subsets_teste, CFG.pastas_patologia,
                                             escolher_arquivo_da_serie, numero_paciente_real, args.incluir_fallback)
        print(f"📂 Teste oficial: {len(lista)} recortes (descartadas {desc} séries por fallback).")
        dados = construir_dados(lista, args.tamanho, args.escala, saida / f"cache_teste_{args.tamanho}.npz")
        d = filtrar(dados, dados["ok"])
        probs = []
        for k in range(1, args.n_folds + 1):
            caminho = saida / f"modelo_v2_dobra_{k}.pth"
            if not caminho.exists():
                raise SystemExit(f"❌ Falta {caminho}. Rode o K-fold antes.")
            m = MultiTaskResNet50(pesos_imagenet=False, dropout=0.0).to(device).to(memory_format=torch.channels_last)
            m.load_state_dict(torch.load(caminho, map_location=device))
            probs.append(prever(m, d["X"], device, tta=True))
            print(f"   modelo da dobra {k} aplicado")
        p = np.mean(probs, axis=0)
        nucleo.relatorio(d["y_pat"], p, d["y_ach"], d["area"],
                         titulo="TESTE OFICIAL — ensemble dos modelos das dobras + TTA (patologia)")
        print("⚠️  Este é o número a reportar. Não rode de novo para 'melhorar' o resultado.")
        return

    # ---------------------------------------------------------------- K-FOLD
    lista, desc = nucleo.listar_recortes(CFG.raiz_base, CFG.subsets_treino, CFG.pastas_patologia,
                                         escolher_arquivo_da_serie, numero_paciente_real, args.incluir_fallback)
    if args.rapido:
        rng = random.Random(CFG.semente)
        lista = rng.sample(lista, min(240, len(lista)))
    print(f"📂 Pool de treino: {len(lista)} recortes (descartadas {desc} séries por fallback).")
    dados = construir_dados(lista, args.tamanho, args.escala,
                            saida / f"cache_treino_{args.tamanho}_{len(lista)}.npz")
    d = filtrar(dados, dados["ok"])

    n = len(d["y_pat"])
    oof = np.full(n, np.nan)
    dobra_de = np.zeros(n, dtype=int)
    gkf = GroupKFold(n_splits=args.n_folds)
    for k, (idx_tr, idx_va) in enumerate(gkf.split(np.arange(n), groups=d["pac"]), start=1):
        if args.rapido and k > 1:
            break
        tr, va = filtrar(d, idx_tr), filtrar(d, idx_va)
        comuns = set(tr["pac"].tolist()) & set(va["pac"].tolist())
        print(f"\n{'=' * 80}\n DOBRA {k}/{args.n_folds}: {len(idx_tr)} treino / {len(idx_va)} validação | "
              f"pacientes {len(set(tr['pac'].tolist()))}/{len(set(va['pac'].tolist()))} | em comum: {len(comuns)}\n{'=' * 80}")
        t0 = time.time()
        caminho_modelo = saida / f"modelo_v2_dobra_{k}.pth"
        if args.retomar and caminho_modelo.exists():
            ema = MultiTaskResNet50(pesos_imagenet=False, dropout=0.0).to(device).to(memory_format=torch.channels_last)
            ema.load_state_dict(torch.load(caminho_modelo, map_location=device))
            print(f"   ↪ dobra {k}: modelo já treinado, carregado de {caminho_modelo.name}")
        else:
            ema = treinar_dobra(tr, va, args, device, f"dobra {k}")
            torch.save(ema.state_dict(), caminho_modelo)
        oof[idx_va] = prever(ema, va["X"], device, tta=True)
        dobra_de[idx_va] = k
        m = nucleo.metricas_binarias(va["y_pat"], oof[idx_va])
        print(f"   ✔ dobra {k} (TTA, pesos EMA finais): acc {m['acc']*100:.1f}% AUC {m['auc']:.3f} "
              f"sens {m['sens']*100:.1f}% espec {m['espec']*100:.1f}% | {(time.time() - t0) / 60:.1f} min")

    feitos = ~np.isnan(oof)
    with open(saida.parent / ("oof_v2_rapido.csv" if args.rapido else "oof_v2.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dobra", "paciente", "caminho", "y_patologia", "y_achado", "p_maligno", "area_px"])
        for i in np.where(feitos)[0]:
            w.writerow([dobra_de[i], d["pac"][i], d["caminhos"][i], d["y_pat"][i], d["y_ach"][i],
                        f"{oof[i]:.5f}", int(d["area"][i])])
    nucleo.relatorio(d["y_pat"][feitos], oof[feitos], d["y_ach"][feitos], d["area"][feitos],
                     dobras=dobra_de[feitos], titulo="MARIA v2 — RESULTADO OUT-OF-FOLD (patologia, TTA, sem escolha de época)")
    print("Baseline (modelo atual, K-fold corrigido): acc 74,1% | AUC 0,803 | sens 68,2% | espec 78,3%")
    print("Critério para adotar o v2: AUC +0,01 e acurácia +1 ponto, melhorando em >= 4 das 5 dobras,")
    print("sem piorar a sensibilidade nos recortes pequenos (baseline: 47,1%).")


if __name__ == "__main__":
    main()
