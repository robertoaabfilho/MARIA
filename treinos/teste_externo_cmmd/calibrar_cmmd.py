"""
Item 3: calibração da P(maligno) e dos limites de prioridade com MAMOGRAFIA DIGITAL (CMMD), metade/metade por paciente.

Hoje a calibração (Platt) e os limites (alta >= 0,50; média >= 0,20) vêm do CBIS-DDSM (filme). Aqui:
  - metade A dos pacientes: ajusta Platt sobre a P da mama (maior P entre as caixas, como no teste) e escolhe o
    limite de prioridade ALTA que dá a sensibilidade-alvo (padrão 90%) e o de MÉDIA (98%);
  - metade B (nunca usada no ajuste): compara calibração atual × calibração CMMD: erro de calibração (ECE),
    Brier, e sensibilidade/especificidade das prioridades.
Critério (definido antes): adotar se, na metade B, o ECE cair E a sensibilidade da prioridade alta não ficar
abaixo da atual menos 2 pontos. A adoção grava um calibracao.json novo (a ordenação dos casos não muda; só a
probabilidade e os limites).
Uso:  python3 calibrar_cmmd.py [--modelo "em uso"] [--sens_alvo 0.90]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
PROJETO = Path.home() / "MARIA/MARIA"


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def platt(p, y, it=100):
    """Ajuste de Platt (a·logit(p) + b) por Newton-Raphson, sem dependências."""
    x, a, b = logit(p), 1.0, 0.0
    for _ in range(it):
        q = 1 / (1 + np.exp(-(a * x + b)))
        g = np.array([np.sum((q - y) * x), np.sum(q - y)])
        w = q * (1 - q)
        Hm = np.array([[np.sum(w * x * x), np.sum(w * x)], [np.sum(w * x), np.sum(w)]]) + 1e-6 * np.eye(2)
        a, b = np.array([a, b]) - np.linalg.solve(Hm, g)
    return float(a), float(b)


def aplicar(p, a, b):
    return 1 / (1 + np.exp(-(a * logit(p) + b)))


def ece(prob, y, n=10):
    k = np.clip((prob * n).astype(int), 0, n - 1)
    return float(sum(abs(prob[k == i].mean() - y[k == i].mean()) * (k == i).mean() for i in range(n) if (k == i).any()))


def limiar_sens(p, y, alvo):
    """Maior limiar com sensibilidade >= alvo."""
    pos = np.sort(p[y == 1])[::-1]
    return float(pos[min(len(pos) - 1, int(np.ceil(alvo * len(pos))) - 1)])


def medidas(pc, y, alta, media):
    return {"sens_alta": float((pc[y == 1] >= alta).mean()), "espec_alta": float((pc[y == 0] < alta).mean()),
            "sens_media_ou_alta": float((pc[y == 1] >= media).mean()), "espec_media_ou_alta": float((pc[y == 0] < media).mean()),
            "ece": ece(pc, y), "brier": float(np.mean((pc - y) ** 2))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="item2_cdd+contexto",
                    help="coluna de caixas_previsoes.csv (sem o p_), ou A+B = média de duas colunas")
    ap.add_argument("--sens_alvo", type=float, default=0.90)
    ap.add_argument("--adotar", action="store_true", help="grava o calibracao.json novo se o critério for atendido")
    args = ap.parse_args()
    d = pd.read_csv(AQUI / "resultados/previsoes_por_mama.csv")
    cx = pd.read_csv(AQUI / "resultados/caixas_previsoes.csv")
    partes = args.modelo.split("+")
    cx["_p"] = cx[[f"p_{x}" for x in partes]].mean(axis=1)
    d[f"p_{args.modelo}"] = d.mama.map(cx.groupby("mama")["_p"].max()).fillna(0.0)
    d = d[d[f"p_{args.modelo}"] > 0]                     # mamas sem caixa ficam com P = 0 nas duas calibrações
    chave = "patologia_contexto" if len(partes) > 1 else "patologia"
    chave_prio = "prioridade_contexto" if len(partes) > 1 else "prioridade"
    pac = np.array(sorted(d.ID1.unique()))
    rng = np.random.default_rng(2026)
    A = set(rng.choice(pac, len(pac) // 2, replace=False))
    da, db = d[d.ID1.isin(A)], d[~d.ID1.isin(A)]
    cal = json.loads((PROJETO / "modelo/calibracao.json").read_text(encoding="utf-8"))
    atual = cal.get(chave) or cal["patologia"]
    lim_atual = cal.get(chave_prio) or cal["prioridade"]
    a, b = platt(da[f"p_{args.modelo}"].to_numpy(), da.y.to_numpy())
    pa = aplicar(da[f"p_{args.modelo}"].to_numpy(), a, b)
    alta, media = limiar_sens(pa, da.y.to_numpy(), args.sens_alvo), limiar_sens(pa, da.y.to_numpy(), 0.98)
    pb = db[f"p_{args.modelo}"].to_numpy()
    yb = db.y.to_numpy()
    antes = medidas(aplicar(pb, atual["a"], atual["b"]), yb, lim_atual["alta"], lim_atual["media"])
    depois = medidas(aplicar(pb, a, b), yb, alta, media)
    print(f"CMMD, modelo '{args.modelo}': metade A {len(da)} mamas (ajuste) | metade B {len(db)} mamas (avaliação)")
    print(f"calibração CMMD: a={a:.3f} b={b:.3f} | prioridade alta >= {alta:.2f}, média >= {media:.2f} "
          f"(sensibilidade-alvo {args.sens_alvo:.0%})")
    print(f"{'metade B':<22}{'ECE':>7}{'Brier':>8}{'sens alta':>11}{'espec alta':>12}{'sens méd+alta':>15}{'espec méd+alta':>16}")
    for nome, m in (("calibração atual", antes), ("calibração CMMD", depois)):
        print(f"{nome:<22}{m['ece']:>7.3f}{m['brier']:>8.3f}{m['sens_alta']:>10.0%}{m['espec_alta']:>12.0%}"
              f"{m['sens_media_ou_alta']:>15.0%}{m['espec_media_ou_alta']:>16.0%}")
    ok = depois["ece"] < antes["ece"] and depois["sens_alta"] >= antes["sens_alta"] - 0.02
    print("DECISÃO:", "ADOTAR a calibração do CMMD" if ok else "manter a calibração atual")
    rel = {"modelo": args.modelo, "a": a, "b": b, "alta": alta, "media": media, "metade_B_antes": antes,
           "metade_B_depois": depois, "adotar": ok, "n_A": len(da), "n_B": len(db)}
    (AQUI / "resultados/calibracao_cmmd.json").write_text(json.dumps(rel, indent=1, ensure_ascii=False), encoding="utf-8")
    if ok and args.adotar:
        # ajuste final com TODO o CMMD (A + B), mesmos critérios
        p_all, y_all = d[f"p_{args.modelo}"].to_numpy(), d.y.to_numpy()
        a2, b2 = platt(p_all, y_all)
        pc = aplicar(p_all, a2, b2)
        cal[chave] = {"metodo": "platt", "a": a2, "b": b2, "n": int(len(d)),
                            "origem": "CMMD (mamografia digital, China; mama = maior P entre as caixas do detector), "
                                      "metade/metade por paciente para validar", "avaliacao_metade_B": {"antes": antes, "depois": depois},
                            "anterior": atual}
        cal[chave_prio] = {"alta": round(limiar_sens(pc, y_all, args.sens_alvo), 3), "media": round(limiar_sens(pc, y_all, 0.98), 3),
                             "nota": f"limites sobre a P calibrada: alta = sensibilidade {args.sens_alvo:.0%} no CMMD, "
                                     "média = 98%", "anterior": lim_atual}
        (PROJETO / "modelo/calibracao.json").write_text(json.dumps(cal, indent=2, ensure_ascii=False), encoding="utf-8")
        print("✅ calibracao.json atualizado (anterior guardado dentro do próprio arquivo)")


if __name__ == "__main__":
    main()
