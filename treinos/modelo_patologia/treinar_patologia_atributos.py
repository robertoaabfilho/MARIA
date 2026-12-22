"""
================================================================================
 MARIA — patologia (Mammo-CLIP b2) com ALVOS AUXILIARES de atributos da lesão
================================================================================
Item 2 das sugestões: além de benigno/maligno (e do achado, já usado), o modelo aprende a prever os
atributos que o radiologista descreve no CBIS-DDSM — forma e margem da massa, tipo e distribuição da
calcificação e sutileza. Os atributos são só ALVOS de treino (cabeças extras), NUNCA entrada: na hora de
usar, o modelo recebe só a imagem. As cabeças extras são descartadas ao exportar para o maria.py.

Protocolo IGUAL ao do modelo em uso (kfold_mc_recorte_512_final), para a comparação ser justa:
  mesmo cache de recortes (512 px), MESMAS 5 dobras (--folds_de oof.csv do modelo em uso), mesmo treino
  extra (teste oficial, só treino), mesmo encoder e hiperparâmetros (15 épocas, 2 congeladas, EMA, TTA).
  A única diferença entre "controle" e "atributos" é --peso_atributos (0 = controle).

Uso (de dentro desta pasta):
  python3 treinar_patologia_atributos.py --nome controle  --peso_atributos 0
  python3 treinar_patologia_atributos.py --nome atributos --peso_atributos 0.1
  python3 avaliar_atributos.py                          (compara os dois e o modelo em uso)
  (ou ./rodar_comparacao.sh, que faz os três em sequência)

Saída em resultados/<nome>/: modelo_dobra_k.pth (com as cabeças extras), modelo_dobra_k_maria.pth (sem elas,
no formato do maria.py), oof.csv (previsões fora-da-dobra), vocab.json (classes de cada atributo).
"""
import argparse
import copy
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI / "legado"))     # treinar_patologia_v2, mammoclip_util e maria_v2_nucleo (compilados)
sys.path.insert(0, str(AQUI))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from tqdm import tqdm  # noqa: E402

import atributos_cbis as AT  # noqa: E402
import mammoclip_util as U  # noqa: E402
import maria_v2_nucleo as nucleo  # noqa: E402
import treinar_patologia_v2 as v2  # noqa: E402
from treinar_maria_cbis_ddsm import CFG, set_seed  # noqa: E402

BASE = Path.home() / "MARIA/treinos/experimentos_patologia"
PADROES = {
    "pesos": Path.home() / "MARIA/pesos_base/mammoclip/b2-model-best-epoch-10.tar",
    "cache": BASE / "kfold_v2/cache_treino_512_2864.npz",
    "treino_extra": BASE / "recortes_teste_512_1.00.npz",
    "folds_de": BASE / "kfold_mc_recorte_512_final/oof.csv",
}


class DS(Dataset):
    def __init__(self, X, y_pat, y_ach, y_atr):
        self.X, self.y_pat, self.y_ach, self.y_atr = X, y_pat, y_ach, y_atr

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        img = torch.from_numpy(self.X[i]).float().div_(255.0).unsqueeze(0)
        return v2.aumentar(img), int(self.y_pat[i]), int(self.y_ach[i]), torch.from_numpy(self.y_atr[i])


class ClassificadorAtributos(nn.Module):
    """Encoder do Mammo-CLIP + patologia + achado + uma cabeça por atributo.
    forward() devolve (patologia, achado), como o modelo em uso; forward_tudo() devolve também os atributos."""

    def __init__(self, encoder, n_classes, dropout=0.3):
        super().__init__()
        self.encoder = encoder
        n = encoder.num_features
        self.dropout = nn.Dropout(dropout)
        self.fc_patologia = nn.Linear(n, 2)
        self.fc_achado = nn.Linear(n, 2)
        self.aux = nn.ModuleDict({a: nn.Linear(n, k) for a, k in n_classes.items()})
        self.congelado = False

    def definir_congelado(self, congelar):
        self.congelado = congelar
        for p in self.encoder.parameters():
            p.requires_grad_(not congelar)

    def _caracteristicas(self, x):
        if self.congelado:
            with torch.no_grad():
                return self.dropout(self.encoder(x))
        return self.dropout(self.encoder(x))

    def forward(self, x):
        f = self._caracteristicas(x)
        return self.fc_patologia(f), self.fc_achado(f)

    def forward_tudo(self, x):
        f = self._caracteristicas(x)
        return self.fc_patologia(f), self.fc_achado(f), {a: h(f) for a, h in self.aux.items()}

    def train(self, modo=True):
        super().train(modo)
        if self.congelado:
            self.encoder.eval()
        return self


def estado_para_maria(estado):
    """Tira as cabeças extras: o resultado carrega no maria.ClassificadorMammoCLIP (encoder + 2 cabeças)."""
    return {k: v for k, v in estado.items() if not k.startswith("aux.")}


def _ce(crit, s, y):
    """Entropia cruzada ignorando -100; 0 se o lote não tem nenhum rótulo daquele atributo."""
    return crit(s, y) if bool((y >= 0).any()) else s.sum() * 0.0


def treinar_dobra(tr, va, args, device, rotulo, n_classes):
    enc = U.carregar_encoder_ep(str(args.pesos), "b2")
    modelo = ClassificadorAtributos(enc, n_classes, dropout=args.dropout).to(device).to(memory_format=torch.channels_last)
    modelo.definir_congelado(args.epocas_congeladas > 0)
    ema = copy.deepcopy(modelo).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    contagem = np.bincount(tr["y_pat"], minlength=2).astype(float)
    pesos = torch.tensor(len(tr["y_pat"]) / (2.0 * np.maximum(contagem, 1)), dtype=torch.float32, device=device)
    crit_pat = nn.CrossEntropyLoss(weight=pesos, label_smoothing=args.suavizacao)
    crit_ach = nn.CrossEntropyLoss(label_smoothing=args.suavizacao)
    crit_atr = nn.CrossEntropyLoss(label_smoothing=args.suavizacao, ignore_index=-100)

    cabecas = [p for n_, p in modelo.named_parameters() if not n_.startswith("encoder.")]
    otim = torch.optim.AdamW([{"params": modelo.encoder.parameters(), "lr": args.lr_encoder},
                              {"params": cabecas, "lr": args.lr_cabeca}], weight_decay=args.weight_decay)
    loader = DataLoader(DS(tr["X"], tr["y_pat"], tr["y_ach"], tr["y_atr"]), batch_size=args.batch_size,
                        shuffle=True, num_workers=CFG.num_workers, drop_last=True, pin_memory=True)
    passos_total, aquecimento = args.epocas * len(loader), max(1, len(loader))

    def fator_lr(passo):
        if passo < aquecimento:
            return (passo + 1) / aquecimento
        t = (passo - aquecimento) / max(1, passos_total - aquecimento)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * t))

    sched = torch.optim.lr_scheduler.LambdaLR(otim, fator_lr)
    usar_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=usar_amp)
    nomes = list(n_classes)
    passo = 0
    for epoca in range(1, args.epocas + 1):
        if modelo.congelado and epoca > args.epocas_congeladas:
            modelo.definir_congelado(False)
            print(f"   {rotulo}: encoder liberado a partir da época {epoca}")
        modelo.train()
        soma, n = 0.0, 0
        for x, y_pat, y_ach, y_atr in tqdm(loader, desc=f"{rotulo} época {epoca}/{args.epocas}", leave=False):
            x = v2.para_rede(x, device)
            y_pat, y_ach, y_atr = y_pat.to(device), y_ach.to(device), y_atr.to(device)
            otim.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=usar_amp):
                s_pat, s_ach, s_atr = modelo.forward_tudo(x)
                perda = crit_pat(s_pat.float(), y_pat)
                if args.peso_achado > 0:
                    perda = perda + args.peso_achado * _ce(crit_ach, s_ach.float(), y_ach)
                if args.peso_atributos > 0:
                    for j, a in enumerate(nomes):
                        perda = perda + args.peso_atributos * _ce(crit_atr, s_atr[a].float(), y_atr[:, j])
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
        p_val = v2.prever(ema, va["X"], device, tta=False)
        m = nucleo.metricas_binarias(va["y_pat"], p_val)
        print(f"   {rotulo} época {epoca:>2}: perda treino {soma / max(n, 1):.3f} | validação (EMA): "
              f"acc {m['acc']*100:5.1f}%  AUC {m['auc']:.3f}  sens {m['sens']*100:5.1f}%  espec {m['espec']*100:5.1f}%")
    return ema


@torch.no_grad()
def acerto_atributos(modelo, X, y_atr, nomes, device, batch=32):
    """Acurácia de cada cabeça auxiliar na validação (só faz sentido se ela foi treinada)."""
    modelo.eval()
    preds = {a: [] for a in nomes}
    for i in range(0, len(X), batch):
        x = torch.from_numpy(X[i:i + batch]).float().div_(255.0).unsqueeze(1)
        _, _, s = modelo.forward_tudo(v2.para_rede(x, device))
        for a in nomes:
            preds[a].append(s[a].argmax(1).cpu().numpy())
    out = {}
    for j, a in enumerate(nomes):
        p, y = np.concatenate(preds[a]), y_atr[:, j]
        ok = y >= 0
        out[a] = float((p[ok] == y[ok]).mean()) if ok.any() else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nome", required=True, help="subpasta em resultados/ (ex.: controle, atributos)")
    ap.add_argument("--peso_atributos", type=float, default=0.1, help="peso de CADA cabeça de atributo (0 = controle)")
    ap.add_argument("--peso_achado", type=float, default=0.2)
    ap.add_argument("--pesos", type=Path, default=PADROES["pesos"], help="checkpoint do Mammo-CLIP (b2)")
    ap.add_argument("--cache", type=Path, default=PADROES["cache"], help="recortes de treino (512 px)")
    ap.add_argument("--treino_extra", type=Path, nargs="*", default=[PADROES["treino_extra"]],
                    help="um ou mais .npz acrescentados ao treino de todas as dobras e nunca validados "
                         "(padrão: teste oficial do CBIS-DDSM; sem nenhum arquivo = desligado)")
    ap.add_argument("--folds_de", type=Path, default=PADROES["folds_de"], help="oof.csv com as dobras a reaproveitar")
    ap.add_argument("--epocas", type=int, default=15)
    ap.add_argument("--epocas_congeladas", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr_encoder", type=float, default=5e-5)
    ap.add_argument("--lr_cabeca", type=float, default=5e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--suavizacao", type=float, default=0.1)
    ap.add_argument("--ema", type=float, default=0.998)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--dobras", default="1,2,3,4,5", help="quais dobras treinar (ex.: 1 para um teste rápido)")
    ap.add_argument("--rapido", action="store_true", help="teste de fumaça: 1 dobra, 1 época, 200 imagens")
    ap.add_argument("--retomar", action="store_true", help="pula dobras já treinadas")
    args = ap.parse_args()
    if args.rapido:
        args.epocas, args.epocas_congeladas, args.dobras = 1, 0, "1"

    saida = AQUI / "resultados" / args.nome
    saida.mkdir(parents=True, exist_ok=True)
    (saida / "argumentos.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1))
    set_seed(CFG.semente)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    z = np.load(args.cache, allow_pickle=True)
    d = v2.filtrar({k: z[k] for k in z.files}, z["ok"])
    extra = None
    for arq_extra in args.treino_extra or []:
        ze = np.load(arq_extra, allow_pickle=True)
        e = v2.filtrar({k: ze[k] for k in ze.files}, ze["ok"])
        e = {k: e[k] for k in ("X", "y_pat", "y_ach", "pac", "caminhos")}
        print(f"➕ treino extra {Path(arq_extra).name}: {len(e['y_pat'])} imagens ({int(e['y_pat'].sum())} malignas)")
        extra = e if extra is None else {k: np.concatenate([extra[k], e[k]]) for k in e}
    # vocabulário dos atributos: calculado no conjunto todo de treino (principal + extra), igual para todas as dobras
    todos = np.concatenate([d["caminhos"], extra["caminhos"]]) if extra is not None else d["caminhos"]
    tab = AT.tabela()
    _, vocab, _ = AT.rotulos(todos, tab)
    nomes = list(AT.ATRIBUTOS)
    for alvo in ([d] + ([extra] if extra is not None else [])):
        y, _, sem = AT.rotulos(alvo["caminhos"], tab, vocab)
        alvo["y_atr"] = np.stack([y[a] for a in nomes], 1)
        if sem:
            print(f"⚠️  {sem} lesões sem atributos (ficam só com patologia/achado)")
    (saida / "vocab.json").write_text(json.dumps(vocab, indent=1, ensure_ascii=False))
    n_classes = {a: len(vocab[a]) for a in nomes}
    print(f"🖥️  {device} | {args.nome} | peso por atributo {args.peso_atributos} | cabeças: "
          + ", ".join(f"{a}({k})" for a, k in n_classes.items()))

    if args.rapido:
        sel = np.random.default_rng(0).choice(len(d["y_pat"]), 200, replace=False)
        d = v2.filtrar(d, sel)
        extra = None
    with open(args.folds_de, newline="", encoding="utf-8") as f:
        mapa = {l["caminho"]: int(l["dobra"]) for l in csv.DictReader(f)}
    dob = np.array([mapa.get(str(c), 0) for c in d["caminhos"]])
    print(f"   dobras de {args.folds_de.name}: {int((dob > 0).sum())} de {len(dob)} imagens"
          + (f" | treino extra: {len(extra['y_pat'])} imagens" if extra is not None else ""))

    oof = np.full(len(dob), np.nan)
    resumo = []
    chaves = ("X", "y_pat", "y_ach", "y_atr", "pac")
    for k in [int(s) for s in args.dobras.split(",")]:
        idx_tr, idx_va = np.where((dob != k) & (dob > 0))[0], np.where(dob == k)[0]
        if args.rapido:
            idx_tr, idx_va = np.where(dob != k)[0], np.where(dob == k)[0][:40]
        tr, va = v2.filtrar(d, idx_tr), v2.filtrar(d, idx_va)
        if extra is not None:
            tr = {c: np.concatenate([tr[c], extra[c]]) for c in chaves}
        print(f"\n{'=' * 80}\n DOBRA {k}: {len(tr['y_pat'])} treino / {len(va['y_pat'])} validação\n{'=' * 80}")
        t0 = time.time()
        arq = saida / f"modelo_dobra_{k}.pth"
        if args.retomar and arq.exists():
            ema = ClassificadorAtributos(U.criar_encoder_ep("b2"), n_classes, args.dropout).to(device)
            ema.load_state_dict(torch.load(arq, map_location=device))
            print(f"   ↪ dobra {k}: já treinada, carregada")
        else:
            ema = treinar_dobra(tr, va, args, device, f"dobra {k}", n_classes)
            torch.save(ema.state_dict(), arq)
            torch.save(estado_para_maria(ema.state_dict()), saida / f"modelo_dobra_{k}_maria.pth")
        oof[idx_va] = v2.prever(ema, va["X"], device, tta=True)
        m = nucleo.metricas_binarias(va["y_pat"], oof[idx_va])
        acc_atr = acerto_atributos(ema, va["X"], va["y_atr"], nomes, device)
        resumo.append({"dobra": k, "auc": m["auc"], "acc": m["acc"], **{f"acc_{a}": v for a, v in acc_atr.items()}})
        print(f"   ✔ dobra {k} (TTA): acc {m['acc']*100:.1f}% AUC {m['auc']:.3f} | atributos: "
              + ", ".join(f"{a} {v*100:.0f}%" for a, v in acc_atr.items()) + f" | {(time.time() - t0) / 60:.1f} min")

    feitos = ~np.isnan(oof)
    with open(saida / "oof.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dobra", "paciente", "caminho", "y_patologia", "y_achado", "p_maligno", "area_px"])
        for i in np.where(feitos)[0]:
            w.writerow([dob[i], d["pac"][i], d["caminhos"][i], d["y_pat"][i], d["y_ach"][i], f"{oof[i]:.5f}",
                        int(d["area"][i])])
    (saida / "resumo_dobras.json").write_text(json.dumps(resumo, indent=1))
    print(f"\n💾 {saida}")


if __name__ == "__main__":
    main()
