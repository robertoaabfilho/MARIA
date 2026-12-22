#!/usr/bin/env python3
"""
Compara o results_v3.csv (saída do maria_v3.py) com o gabarito.csv da pasta de exemplos.

    python3 conferir_exemplos.py [--resultados results_v3.csv] [--gabarito exemplos_cbis_cdd/gabarito.csv]

Mostra, por exemplo, o rótulo real, a previsão e P(maligno); e o acerto por fonte. Com poucos exemplos isto é
uma conferência de funcionamento, NÃO uma medida de desempenho (os do CBIS-DDSM foram vistos no treino).
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

PASTA = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resultados", default=str(PASTA / "results_v3.csv"))
    ap.add_argument("--gabarito", default=str(PASTA / "exemplos_cbis_cdd" / "gabarito.csv"))
    args = ap.parse_args()

    with open(args.gabarito, newline="", encoding="utf-8") as f:
        gab = {l["amostra"]: l for l in csv.DictReader(f)}
    with open(args.resultados, newline="", encoding="utf-8") as f:
        res = {l["amostra"]: l for l in csv.DictReader(f)}
    comuns = sorted(set(gab) & set(res))
    if not comuns:
        raise SystemExit("❌ Nenhuma amostra em comum. Rode o maria_v3.py na pasta de exemplos e confira o nome das amostras.")
    faltam = sorted(set(gab) - set(res))
    print(f"{len(comuns)} exemplos conferidos" + (f" | sem resultado: {len(faltam)} ({faltam[:2]})" if faltam else ""))
    print("=" * 118)
    print(f"{'AMOSTRA':<46}{'REAL':<10}{'PREVISTO':<11}{'P(MALIGNO)':<12}{'':<3}{'ACHADO REAL':<20}{'ACHADO PREV.'}")
    print("-" * 118)
    por_fonte = defaultdict(lambda: [0, 0, 0, 0])   # n, acertos, tp, fn... (usa índices abaixo)
    stats = defaultdict(lambda: {"n": 0, "ok": 0, "pos": 0, "tp": 0, "neg": 0, "tn": 0})
    for a in comuns:
        g, r = gab[a], res[a]
        real = g["rotulo_real"]
        prev = r["patologia"]
        ok = prev == real
        fonte = g["fonte"].split("-")[0]
        s = stats[fonte]
        s["n"] += 1
        s["ok"] += int(ok)
        if real == "Maligno":
            s["pos"] += 1
            s["tp"] += int(prev == "Maligno")
        else:
            s["neg"] += 1
            s["tn"] += int(prev == "Benigno")
        marca = "✔" if ok else "✘"
        print(f"{a:<46}{real:<10}{prev:<11}{r['p_maligno']:<12}{marca:<3}{g['achado_real']:<20}{r['achado']}")
    print("=" * 118)
    for fonte, s in sorted(stats.items()):
        sens = f"{s['tp'] / s['pos'] * 100:.0f}%" if s["pos"] else "-"
        esp = f"{s['tn'] / s['neg'] * 100:.0f}%" if s["neg"] else "-"
        print(f"{fonte:<8} acerto {s['ok']}/{s['n']} ({s['ok'] / s['n'] * 100:.0f}%) | sensibilidade {sens} | especificidade {esp}")
    print("Poucos exemplos: isto confere o funcionamento, não mede desempenho.")


if __name__ == "__main__":
    main()
