#!/usr/bin/env python3
"""
Baixa séries do TCIA a partir de um manifesto .tcia (ou lista de SeriesInstanceUID), SEM o NBIA Data Retriever
(que não existe para arm64). Usa a API pública do NBIA (CBIS-DDSM é coleção pública, sem login).

    # 1) teste com UMA série
    python3 baixar_series_tcia.py --manifesto faltantes_completas_teste.tcia --destino ~/baixado_faltantes --limite 1
    # 2) tudo (pode ser interrompido e retomado: séries já baixadas são puladas)
    python3 baixar_series_tcia.py --manifesto faltantes_completas_teste.tcia --destino ~/baixado_faltantes

Cada série vira  <destino>/<SeriesInstanceUID>/*.dcm . Depois use:  recuperar_completas_teste.py organizar ...

Se aparecer erro HTTP 401/403/404, me mande a mensagem: o endereço da API pode ter mudado (--endpoint).
"""
import argparse
import io
import sys
import time
import zipfile
from pathlib import Path

import requests

ENDPOINT_PADRAO = "https://services.cancerimagingarchive.net/nbia-api/services/v1/getImage"


def ler_uids(manifesto):
    uids, dentro = [], False
    for linha in Path(manifesto).expanduser().read_text(encoding="utf-8").splitlines():
        linha = linha.strip()
        if dentro and linha:
            uids.append(linha)
        elif linha.startswith("ListOfSeriesToDownload"):
            dentro = True
    if not dentro:   # arquivo só com UIDs, um por linha
        uids = [l.strip() for l in Path(manifesto).expanduser().read_text().splitlines() if l.strip()]
    return list(dict.fromkeys(uids))


def baixar_uma(uid, destino, endpoint, tentativas=4, timeout=300):
    pasta = destino / uid
    if pasta.is_dir() and any(pasta.glob("*.dcm")):
        return "ja_existia", 0
    ultimo = ""
    for t in range(1, tentativas + 1):
        try:
            r = requests.get(endpoint, params={"SeriesInstanceUID": uid}, timeout=timeout, stream=True)
            if r.status_code != 200:
                ultimo = f"HTTP {r.status_code}: {r.text[:200].strip()}"
                if r.status_code in (400, 401, 403, 404):
                    break           # erro que repetir não resolve
                time.sleep(2 * t)
                continue
            dados = io.BytesIO()
            for pedaco in r.iter_content(chunk_size=1 << 20):
                dados.write(pedaco)
            dados.seek(0)
            with zipfile.ZipFile(dados) as z:
                nomes = [n for n in z.namelist() if n.lower().endswith(".dcm")]
                if not nomes:
                    ultimo = f"zip sem .dcm (conteúdo: {z.namelist()[:3]})"
                    break
                pasta.mkdir(parents=True, exist_ok=True)
                for n in nomes:
                    (pasta / Path(n).name).write_bytes(z.read(n))
            return "baixada", len(nomes)
        except zipfile.BadZipFile:
            ultimo = "resposta não é um zip (a API pode ter exigido login ou mudado)"
            break
        except requests.RequestException as e:
            ultimo = f"rede: {e}"
            time.sleep(2 * t)
    return f"falhou: {ultimo}", 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifesto", required=True)
    ap.add_argument("--destino", required=True)
    ap.add_argument("--endpoint", default=ENDPOINT_PADRAO)
    ap.add_argument("--limite", type=int, default=None, help="baixa só as N primeiras (para testar)")
    args = ap.parse_args()

    uids = ler_uids(args.manifesto)
    if args.limite:
        uids = uids[:args.limite]
    destino = Path(args.destino).expanduser()
    destino.mkdir(parents=True, exist_ok=True)
    print(f"📋 {len(uids)} séries -> {destino}\n   endpoint: {args.endpoint}")
    ok, falhas, arquivos = 0, [], 0
    for i, uid in enumerate(uids, 1):
        estado, n = baixar_uma(uid, destino, args.endpoint)
        if estado in ("baixada", "ja_existia"):
            ok += 1
            arquivos += n
            print(f"  [{i}/{len(uids)}] {uid[-12:]} {estado}" + (f" ({n} arquivos)" if n else ""), flush=True)
        else:
            falhas.append((uid, estado))
            print(f"  [{i}/{len(uids)}] {uid[-12:]} {estado}", flush=True)
            if i == 1 and len(uids) > 1 and "HTTP 4" in estado:   # erro de API logo de cara: não insiste nas outras
                print("⛔ Erro logo na primeira série: parando (o problema é de acesso, não de uma série específica).")
                break
    print(f"\n✅ {ok} séries ok ({arquivos} arquivos novos) | ❌ {len(falhas)} falharam")
    if falhas:
        with open(destino / "falhas_download.txt", "w") as f:
            f.writelines(f"{u}\t{e}\n" for u, e in falhas)
        print(f"   lista em {destino / 'falhas_download.txt'} (rode de novo para tentar só as que faltam)")
    sys.exit(0 if not falhas else 1)


if __name__ == "__main__":
    main()
