#!/bin/bash
# Conferência do híbrido GMIC + MARIA (roda o código do GMIC; ~10-15 min com GPU).
#   1) ponte (modelo/gmic_maria.py) reproduz o teste do CMMD + conferência no CDD-CESM (nada ajustado)
#   2) maria.py nos exemplos, com o GMIC
#   3) testes automatizados, incluindo os lentos (regressão dos exemplos, GMIC, PACS simulado)
# Uso:  bash ~/MARIA/treinos/comparacao_gmic/conferir_hibrido.sh
# O log completo fica em ~/MARIA/treinos/comparacao_gmic/resultados/conferencia_hibrido.log
AQUI="$(cd "$(dirname "$0")" && pwd)"
MARIA="$HOME/MARIA/MARIA"
LOG="$AQUI/resultados/conferencia_hibrido.log"
{
  echo "===== 1) ponte + CDD-CESM ($(date '+%F %T'))"
  python3 "$AQUI/avaliar_hibrido_cdd.py" 2>&1 | grep -v "Warning\|warnings.warn"
  echo "===== 2) maria.py nos exemplos, com o GMIC ($(date '+%F %T'))"
  cd "$MARIA/modelo" && python3 maria.py --pasta ../exemplos --planilha ../exemplos/planilha_medico.csv \
      --saida_csv "$AQUI/resultados/exemplos_com_gmic.csv" 2>&1 | grep -v "it/s\|s/it\|Warning\|warnings.warn" | tail -40
  echo "===== 3) testes (com os lentos) ($(date '+%F %T'))"
  cd "$MARIA" && MARIA_TESTES_LENTOS=1 python3 -m pytest testes -q 2>&1 | tail -15
  echo "===== fim ($(date '+%F %T'))"
} 2>&1 | tee "$LOG"
