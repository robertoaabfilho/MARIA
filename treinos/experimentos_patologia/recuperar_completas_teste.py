#!/usr/bin/env python3
"""
Recupera as MAMOGRAFIAS COMPLETAS do teste oficial do CBIS-DDSM que ficaram de fora do contexto
(motivo 'sem_completa' em contexto_teste_falhas.csv).

Três passos (cada um é um subcomando):

 1) diagnosticar  — descobre se as séries faltam MESMO na sua pasta (ou se estão em outro lugar e é erro de busca)
                    e, com os CSVs do CBIS-DDSM, gera um manifesto do TCIA só com as séries que faltam.
      python3 recuperar_completas_teste.py diagnosticar \
          --raiz ~/CBIS_DDSM/cbis_ddsm_organizado --falhas contexto_teste_falhas.csv \
          --csv_teste mass_case_description_test_set.csv calc_case_description_test_set.csv

    Saídas: faltantes_completas_teste.tcia (abra no NBIA Data Retriever) e faltantes_completas_teste.csv

 2) baixe o .tcia no NBIA Data Retriever (mesmo programa que você usou antes) para uma pasta nova, ex.: ~/baixado_faltantes

 3) organizar     — copia as séries baixadas para dentro da sua pasta organizada (subset/PATOLOGIA/<SeriesUID>/)
      python3 recuperar_completas_teste.py organizar \
          --baixado ~/baixado_faltantes --raiz ~/CBIS_DDSM/cbis_ddsm_organizado \
          --csv_teste mass_case_description_test_set.csv calc_case_description_test_set.csv [--simular]

Depois: python3 gerar_contexto.py --conjunto teste   (refaz o contexto do teste, agora com mais lesões)

Os CSVs (mass_case_description_test_set.csv e calc_case_description_test_set.csv) vêm da própria página do CBIS-DDSM
no TCIA ("Data Access": 'Mass-Test/Calc-Test description CSV').
"""
import argparse
import csv
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import pydicom

REGEX_PID = re.compile(r"(Mass|Calc)-(Training|Test)_P_(\d+)_(LEFT|RIGHT)_(CC|MLO)(?:_(\d+))?")
CABECALHO_TCIA = (
    "downloadServerUrl=https://public.cancerimagingarchive.net/nbia-download/servlet/DownloadServlet\n"
    "includeAnnotation=true\nnoOfrRetry=4\ndatabasketId=manifest-faltantes-completas-teste.tcia\n"
    "manifestVersion=3.0\nListOfSeriesToDownload=\n"
)


def chave(pid):
    m = REGEX_PID.search(str(pid))
    if not m:
        return None, None
    return (f"{m.group(1)}-{m.group(2)}", f"P_{m.group(3)}", m.group(4), m.group(5)), m.group(6)


def cabecalho(caminho):
    try:
        return pydicom.dcmread(str(caminho), stop_before_pixels=True)
    except Exception:
        return None


def ler_csv_caso(caminhos):
    """CSVs de descrição do CBIS-DDSM -> {chave: {'serie': UID da mamografia completa, 'patologia': ...}}"""
    saida = {}
    for arq in caminhos:
        with open(arq, newline="", encoding="utf-8-sig") as f:
            for l in csv.DictReader(f):
                l = {(k or "").strip(): (v or "").strip() for k, v in l.items()}
                col_img = next((k for k in l if re.search(r"^image file path", k, re.I)), None)
                col_pat = next((k for k in l if re.search(r"^pathology", k, re.I)), None)
                if not col_img:
                    continue
                partes = [p for p in l[col_img].replace("\\", "/").split("/") if p]
                if len(partes) < 3:
                    continue
                k, _les = chave(partes[0])
                if k is None:
                    continue
                saida[k] = {"serie": partes[2], "patologia": (l.get(col_pat) or "").replace(" ", "_").upper()}
    return saida


def mapa_por_serie(info):
    """{SeriesInstanceUID da mamografia completa: (chave, patologia)}"""
    return {v["serie"]: (k, v["patologia"]) for k, v in info.items()}


def varrer_completas(raiz):
    """Chaves (grupo, paciente, lado, vista) das mamografias completas JÁ presentes, por subset onde foram achadas."""
    presentes = defaultdict(set)
    n = 0
    for f in Path(raiz).rglob("*.dcm"):
        ds = cabecalho(f)
        n += 1
        if ds is None:
            continue
        k, lesao = chave(getattr(ds, "PatientID", ""))
        desc = str(getattr(ds, "SeriesDescription", "")).lower()
        if k is not None and lesao is None and "full" in desc:
            presentes[k].add(str(f.relative_to(raiz)).split("/")[0])
    return presentes, n


def diagnosticar(args):
    raiz = Path(args.raiz).expanduser()
    faltas = []
    with open(args.falhas, newline="", encoding="utf-8") as f:
        for l in csv.DictReader(f):
            if str(l["motivo"]).startswith("sem_completa"):
                faltas.append(l["caminho_recorte"])
    print(f"📂 {len(faltas)} lesões 'sem_completa' no arquivo de falhas")
    chaves = {}
    for c in faltas:
        ds = cabecalho(c)
        if ds is None:
            continue
        k, _ = chave(getattr(ds, "PatientID", ""))
        if k:
            chaves.setdefault(k, 0)
            chaves[k] += 1
    print(f"   = {len(chaves)} mamografias completas distintas (paciente+lado+vista) que faltam")
    print(f"🔎 Varrendo {raiz} para ver o que existe (só cabeçalhos; alguns minutos) ...")
    presentes, n_arq = varrer_completas(raiz)
    print(f"   {n_arq} arquivos .dcm lidos | {len(presentes)} mamografias completas presentes no total")
    em_outro = [k for k in chaves if k in presentes]
    ausentes = [k for k in chaves if k not in presentes]
    print(f"\n   Faltam de verdade (não existem na pasta): {len(ausentes)}")
    print(f"   Existem, mas o gerar_contexto não achou: {len(em_outro)}"
          + (f"  (ex.: {em_outro[:3]} em {[sorted(presentes[k]) for k in em_outro[:3]]})" if em_outro else ""))
    por_grupo = Counter(k[0] for k in ausentes)
    print(f"   Ausentes por subset: {dict(por_grupo)}")
    if em_outro:
        print("   ⚠️  Esses casos indicam erro de BUSCA (não de download). Me mande esta saída.")
    if not args.csv_teste:
        print("\n(Para gerar o manifesto de download, rode de novo com --csv_teste <os 2 CSVs do teste>.)")
        return
    info = ler_csv_caso(args.csv_teste)
    sem_info = [k for k in ausentes if k not in info]
    series = sorted({info[k]["serie"] for k in ausentes if k in info})
    print(f"\n📋 Séries a baixar: {len(series)} (sem correspondência nos CSVs: {len(sem_info)})")
    with open("faltantes_completas_teste.tcia", "w", encoding="utf-8") as f:
        f.write(CABECALHO_TCIA + "\n".join(series) + "\n")
    with open("faltantes_completas_teste.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["grupo", "paciente", "lado", "vista", "series_uid", "patologia"])
        for k in sorted(ausentes):
            if k in info:
                w.writerow([*k, info[k]["serie"], info[k]["patologia"]])
    print("💾 faltantes_completas_teste.tcia  |  faltantes_completas_teste.csv")
    print("   Abra o .tcia no NBIA Data Retriever, baixe numa pasta NOVA e depois rode o subcomando 'organizar'.")


def organizar(args):
    """Copia cada série baixada para raiz/<subset>/<PATOLOGIA>/<SeriesUID>/ e, na CÓPIA, ajusta o cabeçalho:
    o DICOM baixado vem com PatientID como 'P_00905_RIGHT_CC.dcm' (sem 'Calc-Test') e sem SeriesDescription; o
    gerar_contexto precisa de 'Calc-Test_P_00905_RIGHT_CC' e de uma descrição 'full'. Os originais não são alterados."""
    raiz = Path(args.raiz).expanduser()
    info = ler_csv_caso(args.csv_teste)
    por_serie = mapa_por_serie(info)
    copiados, pulados, sem_info = 0, Counter(), Counter()
    for f in sorted(Path(args.baixado).expanduser().rglob("*.dcm")):
        try:
            ds = pydicom.dcmread(str(f))
        except Exception:
            pulados["ilegivel"] += 1
            continue
        uid = str(getattr(ds, "SeriesInstanceUID", "")) or f.parent.name
        if uid in por_serie:
            k, patologia = por_serie[uid]
        else:   # plano B: PatientID já no padrão
            k, _l = chave(getattr(ds, "PatientID", ""))
            patologia = info.get(k, {}).get("patologia") if k else None
        if k is None or not patologia:
            sem_info[uid[-12:]] += 1
            continue
        destino = raiz / k[0] / patologia / uid / f.name
        if destino.exists():
            pulados["ja_existia"] += 1
            continue
        if not args.simular:
            ds.PatientID = f"{k[0]}_{k[1]}_{k[2]}_{k[3]}"
            ds.SeriesDescription = "full mammogram images"
            destino.parent.mkdir(parents=True, exist_ok=True)
            ds.save_as(str(destino))
        copiados += 1
    print(f"{'(simulação) ' if args.simular else ''}arquivos copiados: {copiados} | pulados: {dict(pulados)} | "
          f"sem correspondência nos CSVs: {sum(sem_info.values())}")
    if sem_info:
        print("   ex. (final do UID):", list(sem_info)[:3])
    print("Próximo passo: python3 gerar_contexto.py --conjunto teste")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("diagnosticar")
    d.add_argument("--raiz", required=True)
    d.add_argument("--falhas", required=True)
    d.add_argument("--csv_teste", nargs="*", default=None)
    o = sub.add_parser("organizar")
    o.add_argument("--baixado", required=True)
    o.add_argument("--raiz", required=True)
    o.add_argument("--csv_teste", nargs="+", required=True)
    o.add_argument("--simular", action="store_true")
    args = ap.parse_args()
    (diagnosticar if args.cmd == "diagnosticar" else organizar)(args)


if __name__ == "__main__":
    main()
