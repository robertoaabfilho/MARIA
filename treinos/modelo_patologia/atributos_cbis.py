"""
Atributos das lesões do CBIS-DDSM usados como ALVOS AUXILIARES no treino da patologia (nunca como entrada).

Cabeças auxiliares (uma por atributo; -100 = não se aplica / desconhecido, ignorado na perda):
  forma       massas: ROUND, OVAL, LOBULATED, IRREGULAR, ARCHITECTURAL_DISTORTION, ...
  margem      massas: CIRCUMSCRIBED, OBSCURED, MICROLOBULATED, ILL_DEFINED, SPICULATED
  tipo_calc   calcificações: PLEOMORPHIC, AMORPHOUS, FINE_LINEAR_BRANCHING, PUNCTATE, ...
  distrib     calcificações: CLUSTERED, LINEAR, SEGMENTAL, REGIONAL, DIFFUSELY_SCATTERED
  sutileza    todas: 1 (muito sutil) ... 5 (óbvia)  (0 é juntado com 1)

Combinações ("IRREGULAR-ARCHITECTURAL_DISTORTION") ficam com o PRIMEIRO termo. Classes com menos de
MINIMO exemplos no conjunto viram "OUTRO". NÃO usamos "assessment" (BI-RADS do radiologista): é quase o
próprio rótulo de malignidade e ensinaria o modelo a imitar a conclusão, não a ver os sinais.

A chave de cada lesão é o caminho do DICOM do recorte (como nos caches .npz do treino):
.../cbis_ddsm_organizado/<Subset>/<PATOLOGIA>/<SeriesInstanceUID>/1-1.dcm
"""
from pathlib import Path

import numpy as np
import pandas as pd

CBIS = Path.home() / "CBIS_DDSM"
ATRIBUTOS = ("forma", "margem", "tipo_calc", "distrib", "sutileza")
MINIMO = 15


SINONIMOS = {"LUCENT_CENTERED": "LUCENT_CENTER"}      # mesma classe, grafias diferentes no CBIS


def _primeiro(v):
    if not (isinstance(v, str) and v.strip() and v.strip().upper() != "N/A"):
        return None
    t = v.split("-")[0].strip()
    return SINONIMOS.get(t, t)


def tabela():
    """DataFrame indexado pelo SeriesInstanceUID do recorte, com os atributos brutos (texto)."""
    mapa = pd.read_csv(CBIS / "cbis_ddsm_mapeamento_completo.csv", usecols=["SeriesInstanceUID", "PatientID"])
    uid_de = dict(zip(mapa.PatientID, mapa.SeriesInstanceUID))   # "Mass-Training_P_00001_LEFT_CC_1" -> UID
    partes = []
    for tipo in ("mass", "calc"):
        for sub in ("train", "test"):
            d = pd.read_csv(CBIS / f"{tipo}_case_description_{sub}_set.csv")
            d["pid"] = d["cropped image file path"].str.split("/").str[0]
            d["tipo"] = tipo
            partes.append(d)
    c = pd.concat(partes, ignore_index=True).drop_duplicates("pid")
    # o recorte e a máscara têm o MESMO PatientID no TCIA; o mapeamento distingue pela descrição da série
    m = pd.read_csv(CBIS / "cbis_ddsm_mapeamento_completo.csv", usecols=["SeriesInstanceUID", "PatientID",
                                                                          "SeriesDescription"])
    m = m[m.SeriesDescription.str.contains("crop", case=False, na=False)]
    uid_de.update(dict(zip(m.PatientID, m.SeriesInstanceUID)))
    c["uid"] = c["pid"].map(uid_de)
    out = pd.DataFrame({
        "uid": c["uid"],
        "forma": c["mass shape"].map(_primeiro) if "mass shape" in c else None,
        "margem": c["mass margins"].map(_primeiro) if "mass margins" in c else None,
        "tipo_calc": c["calc type"].map(_primeiro) if "calc type" in c else None,
        "distrib": c["calc distribution"].map(_primeiro) if "calc distribution" in c else None,
        "sutileza": c["subtlety"].clip(lower=1).astype("Int64").astype(str),
    }).dropna(subset=["uid"]).drop_duplicates("uid").set_index("uid")
    return out


def rotulos(caminhos, tab=None, vocab=None):
    """caminhos (do .npz) -> ({atributo: vetor int64 com -100 onde não se aplica}, vocab, n_sem_atributo).
    vocab = {atributo: [classes]} (calculado aqui se não for dado; passe o mesmo para treino e avaliação)."""
    tab = tabela() if tab is None else tab
    uids = [Path(str(c)).parent.name for c in caminhos]
    sub = tab.reindex(uids)
    sem = int(sub.isna().all(axis=1).sum())
    if vocab is None:
        vocab = {}
        for a in ATRIBUTOS:
            cont = sub[a].dropna().value_counts()
            classes = sorted(cont[cont >= MINIMO].index.tolist())
            if (cont < MINIMO).any():
                classes.append("OUTRO")
            vocab[a] = classes
    y = {}
    for a in ATRIBUTOS:
        idx = {c: i for i, c in enumerate(vocab[a])}
        y[a] = np.array([-100 if pd.isna(v) else idx.get(v, idx.get("OUTRO", -100)) for v in sub[a]], dtype=np.int64)
    return y, vocab, sem


if __name__ == "__main__":
    import sys
    z = np.load(sys.argv[1] if len(sys.argv) > 1 else
                Path.home() / "MARIA/treinos/experimentos_patologia/kfold_v2/cache_treino_512_2864.npz", allow_pickle=True)
    y, vocab, sem = rotulos(z["caminhos"])
    print(f"{len(z['caminhos'])} lesões | sem atributos: {sem}")
    for a in ATRIBUTOS:
        v = y[a]
        print(f"  {a:<10} {int((v >= 0).sum()):>5} rotuladas | " +
              ", ".join(f"{c}={int((v == i).sum())}" for i, c in enumerate(vocab[a])))
