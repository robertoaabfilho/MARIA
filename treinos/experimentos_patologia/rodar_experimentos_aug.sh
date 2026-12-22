#!/bin/bash
# Roda 3 variantes de aumento de dados em sequência (Mammo-CLIP b2, 512 px / escala 1.0, mesmas dobras e épocas da base).
# Cada uma leva ~2 h (23 min por dobra). Uso:  nohup bash rodar_experimentos_aug.sh > experimentos_aug.log 2>&1 &
cd "$(dirname "$0")"
PESOS=../../pesos_base/mammoclip/b2-model-best-epoch-10.tar   # (movido na organização de 20/11/2026)
for cfg in "forte 0" "base 0.4" "forte 0.4"; do
  set -- $cfg
  nome="kfold_mc_aug_$1_mix$2_512"
  echo "=== $(date) | aug=$1 mixup=$2 -> $nome ==="
  python3 treinar_patologia_mammoclip.py --pesos "$PESOS" --variante b2 --modo ajuste \
    --tamanho 512 --escala 1.0 --aug "$1" --mixup "$2" --pasta_saida "$nome" > "treino_aug_$1_mix$2_512.log" 2>&1
done
echo "=== $(date) | terminado ==="
