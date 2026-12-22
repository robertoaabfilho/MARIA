#!/usr/bin/env python3
"""
Limpa a pasta MARIA.3 deixando SÓ o necessário para rodar o maria_v3.py em outra máquina.

NADA é apagado: o que não é essencial é MOVIDO para MARIA.3/treinos/experimentos_patologia/ (mesmo disco, instantâneo e reversível).
Quando você tiver certeza, apague treinos/experimentos_patologia/ à mão.

Passo 1 (só lista, não mexe em nada):
    python3 limpar_maria3.py --pasta ~/MARIA.3

Passo 2 (move de verdade; pede confirmação):
    python3 limpar_maria3.py --pasta ~/MARIA.3 --aplicar

Passo 3 (teste de que o essencial funciona sozinho):
    python3 limpar_maria3.py --pasta ~/MARIA.3 --testar

Como decide o que é essencial:
  - Parte de maria_v3.py e segue os 'import' (análise estática) dentro de MARIA.3 e MARIA.3/modelo.
  - Mantém os pesos usados na inferência: modelo_v3/mammoclip512_dobra_1..5.pth e os .pth de modelo/.
  - Se modelo_v3/ ainda não existe, CRIA copiando de kfold_mc_recorte_512_final/ (antes de mover qualquer coisa).
  - Documentação (README.md, relatórios .md) é mantida por padrão; use --sem_docs para movê-la também.
  - Os dados brutos (~/CBIS_DDSM) ficam FORA de MARIA.3 e este script não os toca.
"""
import argparse
import ast
import shutil
import subprocess
import sys
from pathlib import Path

PESOS_MC = [f"mammoclip512_dobra_{k}.pth" for k in range(1, 6)]
ORIGEM_MC = "kfold_mc_recorte_512_final"
DOCS = {"README.md", "relatorio.md", "relatorio_modelo_maria_final.md", "proposta_modelo_v2.md"}
PASTA_LIXO = "treinos/experimentos_patologia"
EXTRAS_NUCLEO = ["maria_contexto_nucleo.py"]   # só usado por scripts de exemplos/avaliação; mantido se existir (leve)


def imports_locais(arq, procurar):
    """Módulos .py (nas pastas 'procurar') importados por arq."""
    try:
        arvore = ast.parse(Path(arq).read_text(encoding="utf-8"))
    except Exception:
        return []
    nomes = set()
    for n in ast.walk(arvore):
        if isinstance(n, ast.Import):
            nomes.update(a.name.split(".")[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            nomes.add(n.module.split(".")[0])
    achados = []
    for nome in nomes:
        for pasta in procurar:
            cand = pasta / f"{nome}.py"
            if cand.is_file():
                achados.append(cand)
                break
    return achados


def essenciais(raiz):
    procurar = [raiz, raiz / "modelo"]
    entrada = raiz / "maria_v3.py"
    if not entrada.is_file():
        raise SystemExit(f"❌ {entrada} não encontrado. Rode com --pasta apontando para a MARIA.3.")
    manter, fila = set(), [entrada]
    while fila:
        a = fila.pop()
        if a in manter:
            continue
        manter.add(a)
        fila.extend(imports_locais(a, procurar))
    return manter


def tamanho(p):
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def fmt(n):
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024 or u == "GB":
            return f"{n:.0f} {u}" if u == "B" else f"{n:.1f} {u}"
        n /= 1024


def garantir_pesos_v3(raiz, aplicar):
    pasta = raiz / "modelo_v3"
    faltam = [p for p in PESOS_MC if not (pasta / p).is_file()]
    if not faltam:
        return True
    ok = True
    for k, nome in enumerate(PESOS_MC, 1):
        if nome in faltam:
            src = raiz / ORIGEM_MC / f"modelo_dobra_{k}.pth"
            if not src.is_file():
                print(f"❌ Falta {nome} e também {src}. NÃO limpe antes de recuperar esses pesos.")
                ok = False
                continue
            print(f"   {'copiaria' if not aplicar else 'copiando'}: {src.relative_to(raiz)} -> modelo_v3/{nome}")
            if aplicar:
                pasta.mkdir(exist_ok=True)
                shutil.copy2(src, pasta / nome)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", required=True)
    ap.add_argument("--aplicar", action="store_true", help="move de verdade (padrão: só lista)")
    ap.add_argument("--sem_docs", action="store_true", help="move também README/relatórios")
    ap.add_argument("--testar", action="store_true", help="só testa se o essencial importa e acha os pesos")
    ap.add_argument("--manter", nargs="*", default=[], help="nomes extras (arquivo/pasta na raiz) para manter")
    args = ap.parse_args()
    raiz = Path(args.pasta).expanduser().resolve()
    if not raiz.is_dir():
        raise SystemExit(f"❌ {raiz} não existe.")

    if args.testar:
        r = subprocess.run([sys.executable, "-c",
                            "import maria_v3, sys; print('imports OK')"], cwd=raiz, capture_output=True, text=True)
        print(r.stdout + r.stderr)
        faltam = [p for p in PESOS_MC if not (raiz / "modelo_v3" / p).is_file()]
        mod = sorted((raiz / "modelo").glob("*.pth")) if (raiz / "modelo").is_dir() else []
        print(f"pesos modelo_v3 faltando: {faltam or 'nenhum'} | .pth em modelo/: {[m.name for m in mod]}")
        return

    py = essenciais(raiz)
    manter = {p.resolve() for p in py}
    manter |= {(raiz / "modelo_v3" / p).resolve() for p in PESOS_MC}
    manter |= {p.resolve() for p in (raiz / "modelo").glob("*.pth")} if (raiz / "modelo").is_dir() else set()
    manter |= {(raiz / n).resolve() for n in EXTRAS_NUCLEO if (raiz / n).is_file()}
    manter |= {(raiz / n).resolve() for n in args.manter}
    if not args.sem_docs:
        manter |= {(raiz / n).resolve() for n in DOCS if (raiz / n).is_file()}
    manter.add((raiz / "modelo_v3").resolve())
    manter.add((raiz / "modelo").resolve())

    print(f"📁 {raiz}\n")
    print("1) Pesos do modelo final (modelo_v3):")
    if not garantir_pesos_v3(raiz, args.aplicar):
        raise SystemExit("Interrompido: sem os pesos finais não é seguro limpar.")

    print("\n✅ MANTER (código seguido a partir de maria_v3.py):")
    for p in sorted(py):
        print(f"   {p.relative_to(raiz)}")

    mover, total = [], 0
    for item in sorted(raiz.iterdir()):
        r = item.resolve()
        if item.name == PASTA_LIXO or r in manter:
            continue
        if item.name in ("modelo", "modelo_v3"):
            continue
        mover.append(item)
        total += tamanho(item)
    # dentro de modelo/ e modelo_v3/: o que não é essencial
    for sub in ("modelo", "modelo_v3"):
        d = raiz / sub
        if d.is_dir():
            for item in sorted(d.iterdir()):
                if item.resolve() not in manter:
                    mover.append(item)
                    total += tamanho(item)

    print(f"\n🗑️  MOVER para {PASTA_LIXO}/ ({len(mover)} itens, {fmt(total)}):")
    for item in mover:
        marca = "  ⚠️ " if item.suffix in (".csv", ".log", ".npz") or item.name.startswith(("oof", "kfold", "relat")) else "     "
        print(f"{marca}{item.relative_to(raiz)!s:<55}{fmt(tamanho(item)):>10}")
    print("\n⚠️  = resultados/dados de experimento que NÃO se regeram facilmente (OOF, logs, pesos de treino, npz). "
          "Guarde uma cópia deles em outro lugar se quiser preservar o histórico.")
    print("   Pesos de treino (kfold_*/) são grandes e só servem para retreinar/avaliar; a cópia de uso está em modelo_v3/.")

    if not args.aplicar:
        print("\n(Simulação: nada foi movido. Confira a lista e rode de novo com --aplicar.)")
        return
    if input("\nDigite 'sim' para MOVER esses itens: ").strip().lower() != "sim":
        print("Cancelado.")
        return
    lixo = raiz / PASTA_LIXO
    lixo.mkdir(exist_ok=True)
    for item in mover:
        destino = lixo / item.relative_to(raiz)
        destino.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(item), str(destino))
    print(f"\n✅ Movido para {lixo}. Agora rode:  python3 limpar_maria3.py --pasta {raiz} --testar")
    print(f"   e um teste real:  python3 maria_v3.py --pasta <pasta de exemplos>")
    print(f"   Se tudo estiver certo:  rm -rf {lixo}")


if __name__ == "__main__":
    main()
