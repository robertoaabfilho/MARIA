#!/bin/bash
# Densidade: compara 3 codificadores nas mesmas 5 dobras (512 px). Espera o treino da patologia (item 2) terminar.
cd "$(dirname "$0")"
while pgrep -f "rodar_comparacao.sh|treinar_patologia_atributos|avaliar_atributos" > /dev/null; do sleep 60; done
for a in resnet50 mammoclip_b2 convnext_tiny; do
  [ -f "enc_${a}_oof.npz" ] && continue
  python3 -u treinar_densidade_cv.py --nome "enc_${a}" --arquitetura "$a" --preproc padrao --amostragem nao \
          --epocas 12 > "enc_${a}.log" 2>&1
done
python3 -u comparar_encoders.py 2>&1 | tee comparacao_encoders.log
