#!/bin/bash
# Item 2: treina o CONTROLE (sem atributos) e o modelo com ATRIBUTOS auxiliares nas mesmas dobras e compara.
# Não altera o MARIA em uso: tudo fica em resultados/. Retoma de onde parou se for interrompido.
cd "$(dirname "$0")"
set -e
python3 -u treinar_patologia_atributos.py --nome controle  --peso_atributos 0   --retomar 2>&1 | tr '\r' '\n' | grep --line-buffered -v "it/s\]\|s/it\]" > resultados/treino_controle.log
python3 -u treinar_patologia_atributos.py --nome atributos --peso_atributos 0.1 --retomar 2>&1 | tr '\r' '\n' | grep --line-buffered -v "it/s\]\|s/it\]" > resultados/treino_atributos.log
python3 -u avaliar_atributos.py 2>&1 | tee resultados/comparacao.log
