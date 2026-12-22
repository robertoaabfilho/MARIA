# Treinos e avaliações do MARIA

Esta pasta guarda **o código que gerou os modelos em uso e os números publicados** (README, página "Sobre o modelo",
`modelo/desempenho.json` e `modelo/calibracao.json`), com os **logs** e os **resultados em texto** (JSON, CSV) de
cada etapa. Não é necessária para usar o MARIA, só para conferir ou refazer os resultados.

O que **não** está aqui, por tamanho ou licença:

- **Bases de imagens** (públicas, na The Cancer Imaging Archive): CBIS-DDSM (~160 GB), CDD-CESM e CMMD. Veja as
  citações no [README](../README.md). O CMMD é baixado por `teste_externo_cmmd/baixar_cmmd.py`.
- **Pesos** treinados (`.pth`) e caches de imagens preparadas (`.npz`). Os pesos em uso estão na Release do GitHub.
- **Ponto de partida do Mammo-CLIP** (checkpoint `b2-model-best-epoch-10.tar`, dos autores; CC BY-NC-SA 4.0).
- **Código do GMIC** (NYU, GNU AGPLv3), clonado de github.com/nyukat/GMIC (versão `594029e`) em
  `comparacao_gmic/gmic_repo/`.

> Os scripts foram escritos para a máquina de treino do projeto e usam caminhos fixos como `~/MARIA/dados/...`,
> `~/MARIA/pesos_base/...` e `~/CBIS_DDSM`. Para rodar em outra máquina, ajuste esses caminhos no início de cada
> script. Os logs mostram exatamente o que foi executado e o que saiu.

## De onde vem cada número

| Número publicado | Script | Resultado nesta pasta |
|---|---|---|
| Patologia, AUC 0,841 (validação cruzada por paciente, CBIS-DDSM, 2.781 lesões) | `modelo_patologia/treinar_patologia_atributos.py --nome atributos_cdd` (5 dobras; recorte com CBIS + CDD-CESM, atributos auxiliares) → `gerar_kfold.py` | `modelo_patologia/resultados/atributos_cdd/oof.csv`, `treino_atributos_cdd.log` |
| Ganho dos atributos auxiliares (controle × atributos) | `modelo_patologia/rodar_comparacao.sh`, `avaliar_atributos.py` | `modelo_patologia/resultados/comparacao.log`, `relatorio_comparacao.json` |
| Modelo de contexto (janela da mamografia em volta da lesão) | `experimentos_patologia/gerar_contexto.py` → `experimentos_patologia/treinar_patologia_mammoclip.py` | `experimentos_patologia/treino_contexto_final.log`, `kfold_mc_contexto_512_final/oof.csv` |
| Calibração (Platt) e limites da prioridade da lesão | `gerar_calibracao.py` | → `modelo/calibracao.json` |
| Números e gráficos da página "Sobre o modelo" | `gerar_desempenho.py`, `gerar_kfold.py` | → `modelo/desempenho.json` |
| Achado (massa × microcalcificação), AUC 0,982 | `modelo_achado/treinar_maria_cbis_ddsm.py`, `treinar_maria_multivista.py` | (pesos na Release) |
| Detector de lesões (FROC, caixas falsas por exame normal) | `modelo_deteccao/preparar_deteccao.py`, `preparar_cddcesm_deteccao.py` → `treinar_deteccao.py --com_cdd` → `avaliar_deteccao.py` | `modelo_deteccao/treino_deteccao_cdd.log`, `avaliacao_deteccao.json` |
| Densidade, kappa 0,70 (Mammo-CLIP × ResNet-50) | `modelo_densidade/comparar_encoders.py`, `treinar_densidade_cv.py` → `treinar_densidade.py` → `comparar_no_teste.py` | `modelo_densidade/comparacao_encoders.json`, `dens768_mammoclip.json`, `comparacao_teste_768.log` |
| Validação externa no CMMD, MARIA sozinho: AUC 0,755 por mama | `teste_externo_cmmd/baixar_cmmd.py` → `avaliar_cmmd.py` → `gerar_subgrupos_cmmd.py` | `teste_externo_cmmd/resultados/relatorio.json`, `previsoes_por_mama.csv` |
| Limite 0,37 da prioridade alta (escolhido numa metade do CMMD) | `teste_externo_cmmd/calibrar_cmmd.py` | `teste_externo_cmmd/resultados/calibracao_cmmd.json` |
| GMIC no CMMD (0,778 nas biopsiadas; 0,831 no protocolo do artigo) | `comparacao_gmic/avaliar_gmic_cmmd.py` (v2: vista pelo DICOM) | `comparacao_gmic/resultados/relatorio.json`, `v2_vista/` |
| Híbrido GMIC + MARIA: AUC 0,814 (metade B do CMMD), prioridade alta 81% / 62,5% | `comparacao_gmic/calibrar_hibrido.py --gravar` → `gerar_subgrupos_hibrido.py` | `comparacao_gmic/resultados/calibracao_hibrido.json` |
| Conferência no CDD-CESM (híbrido 0,868 × MARIA 0,879) | `comparacao_gmic/avaliar_hibrido_cdd.py` (`conferir_hibrido.sh`) | `comparacao_gmic/resultados/cdd_relatorio.json`, `conferencia_hibrido.log` |

## Pastas

- `modelo_patologia/` — treino da patologia em uso (com atributos da lesão como alvos auxiliares) e a comparação
  controle × atributos. `legado/`: versões anteriores dos scripts de treino.
- `experimentos_patologia/` — todos os experimentos anteriores da patologia (tamanho da tela, aumentos de dados,
  contexto, conjuntos de redes, avaliação externa antiga no CDD-CESM), com os logs. Mostra o caminho até o modelo
  em uso, inclusive o que não funcionou.
- `modelo_densidade/`, `modelo_deteccao/`, `modelo_achado/` — treino e avaliação desses modelos.
- `teste_externo_cmmd/` — teste externo no CMMD (nunca usado no treino).
- `comparacao_gmic/` — comparação com o GMIC e o híbrido.
- `gerar_*.py` — geram os arquivos que o MARIA lê (`modelo/calibracao.json` e `modelo/desempenho.json`).

## Regras seguidas em todas as avaliações

- Treino e teste **separados por paciente** (nenhuma paciente aparece nos dois lados).
- O **CMMD nunca entra no treino**. Quando algo foi escolhido nele (limite da prioridade alta, escala do híbrido),
  a escolha foi feita numa metade dos pacientes e o resultado é medido na outra.
- Intervalos de confiança de 95% por **bootstrap sobre pacientes** (2.000 repetições, salvo indicação no script).
