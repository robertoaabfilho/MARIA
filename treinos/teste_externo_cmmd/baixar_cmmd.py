"""
Baixa a coleção CMMD (The Chinese Mammography Database, TCIA, licença CC BY 4.0; doi:10.7937/tcia.eqde-4b16)
para ~/MARIA/dados/cmmd/imagens, pela API pública do NBIA (sem login). Retoma de onde parou: séries já
baixadas são puladas. ~23 GB, 1.775 pacientes, 5.202 imagens.
Uso:  python3 baixar_cmmd.py
"""
import io
import json
import time
import zipfile
from pathlib import Path

import requests

DESTINO = Path.home() / "MARIA/dados/cmmd"
API = "https://services.cancerimagingarchive.net/nbia-api/services/v1"


def baixar_serie(s, sessao):
    pasta = DESTINO / "imagens" / s["PatientID"] / s["SeriesInstanceUID"]
    if (pasta / ".ok").is_file():
        return "já tinha"
    for tentativa in range(1, 6):
        try:
            r = sessao.get(f"{API}/getImage", params={"SeriesInstanceUID": s["SeriesInstanceUID"]}, timeout=300)
            r.raise_for_status()
            pasta.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                for nome in z.namelist():
                    alvo = (pasta / Path(nome).name).resolve()
                    if alvo.parent != pasta.resolve() or not nome.lower().endswith(".dcm"):
                        continue                      # só .dcm, sem caminhos fora da pasta
                    alvo.write_bytes(z.read(nome))
            n = len(list(pasta.glob("*.dcm")))
            if n < int(s.get("ImageCount", 1)):
                raise IOError(f"{n} de {s['ImageCount']} imagens")
            (pasta / ".ok").write_text(str(n), encoding="utf-8")
            return "baixada"
        except Exception as e:
            print(f"   {s['PatientID']}: tentativa {tentativa} falhou ({e})", flush=True)
            time.sleep(10 * tentativa)
    return "FALHOU"


def main():
    DESTINO.mkdir(parents=True, exist_ok=True)
    lista = DESTINO / "cmmd_series.json"
    if not lista.is_file():
        r = requests.get(f"{API}/getSeries", params={"Collection": "CMMD"}, timeout=120)
        r.raise_for_status()
        lista.write_text(r.text, encoding="utf-8")
    series = json.loads(lista.read_text(encoding="utf-8"))
    print(f"{len(series)} séries ({sum(float(s.get('FileSize') or 0) for s in series) / 1e9:.1f} GB)", flush=True)
    sessao = requests.Session()
    cont, t0 = {}, time.time()
    for i, s in enumerate(series, 1):
        st = baixar_serie(s, sessao)
        cont[st] = cont.get(st, 0) + 1
        if i % 50 == 0 or i == len(series):
            print(f"{i}/{len(series)} séries | {cont} | {(time.time() - t0) / 60:.0f} min", flush=True)
    print("FIM", cont, flush=True)


if __name__ == "__main__":
    main()
