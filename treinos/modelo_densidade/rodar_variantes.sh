#!/bin/bash
# Variantes do classificador de densidade (rodadas em sequência; escolha pela VALIDAÇÃO)
cd "$(dirname "$0")"
python3 -u treinar_densidade.py --tam 512 --peso4 1 --nome dens_base_512  > var_base_512.log 2>&1
python3 -u treinar_densidade.py --tam 768 --peso4 1 --nome dens_768       > var_768.log 2>&1
python3 -u treinar_densidade.py --tam 512 --peso4 2 --nome dens_512_peso2 > var_512_peso2.log 2>&1
python3 -u treinar_densidade.py --tam 768 --peso4 2 --nome dens_768_peso2 > var_768_peso2.log 2>&1
python3 - <<'PY'
import json
print(f"{'variante':<16}{'VAL kappa':>10}{'VAL dens4':>10}{'VAL d×n':>9} | {'TESTE kappa':>11}{'TESTE dens4':>12}{'TESTE d×n':>10}{'CDD kappa':>10}")
for n in ["dens_base_512", "dens_768", "dens_512_peso2", "dens_768_peso2"]:
    try:
        r = json.load(open(f"{n}.json"))
    except Exception as e:
        print(n, "FALHOU", e); continue
    v, t, c = r["validacao"], r["teste"], r["teste_cdd"]
    print(f"{n:<16}{v['kappa_ponderado']:>10.3f}{v['sens_densidade4']*100:>9.0f}%{v['acc_densa_vs_nao']*100:>8.1f}% | "
          f"{t['kappa_ponderado']:>11.3f}{t['sens_densidade4']*100:>11.0f}%{t['acc_densa_vs_nao']*100:>9.1f}%{c['kappa_ponderado']:>10.3f}")
PY
