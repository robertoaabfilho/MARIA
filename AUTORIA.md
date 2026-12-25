# Autoria e forma de trabalho

O MARIA é um projeto de pesquisa de estudantes do ensino médio do **Colégio Militar de Manaus (CMM)**,
desenvolvido no Núcleo de Apoio à Pesquisa (NAP) do colégio.

## Equipe

| Nome | Papel |
|---|---|
| Emanuelle Soares de Brito e Souza | Estudante pesquisadora |
| Manuella Chaves Costa da Cruz | Estudante pesquisadora |
| Raquel Aguiar do Valle | Estudante pesquisadora |
| Jadson Gabriel Ramos Figueira | Estudante pesquisador |
| Roberto Alexandre Alves Barbosa Filho | Orientador |
| Ada Jamile Gomes de Oliveira | Coorientadora |

## Como o projeto foi desenvolvido

- **As decisões de pesquisa foram tomadas em reuniões da equipe** (estudantes, orientador e coorientadora): a
  pergunta de pesquisa, o que testar, quais resultados aceitar ou descartar, os próximos passos e as mudanças de rumo
  registradas abaixo.
- **Os commits estão na conta do orientador.** As alterações discutidas nas reuniões foram implementadas e enviadas
  ao GitHub pela conta dele. Por isso o histórico do repositório não mostra a participação das estudantes e do
  estudante; ela está registrada nesta página e no diário de bordo do projeto.
- **Uso de assistentes de IA.** Parte do código e da documentação foi escrita com apoio de assistentes de IA — o
  **Claude** (Anthropic; pelo chat, no claude.ai, até a versão 3.1, e pelo Claude Code a partir de 19/11/2026) e, no
  início do projeto, o **Gemini** (Google) — a partir das decisões da equipe. Os commits feitos com esse apoio estão marcados com `Co-Authored-By: Claude`.
  A **primeira versão** (21/09/2026) também foi escrita pelo Claude, a partir de uma especificação (prompt) que as
  estudantes escreveram e corrigiram ([registro](docs/reunioes/2026-06-23.md)); esses primeiros commits foram
  enviados pelo site do GitHub e por isso não têm a marca.
  O assistente escreveu e revisou código; as escolhas de pesquisa, a interpretação dos resultados e a decisão do
  que entra no projeto foram da equipe.
- **Treinamento e testes** foram executados no equipamento do NAP do CMM.

## Registro das principais decisões

Cada linha liga uma decisão às alterações que a implementaram (o código entre parênteses identifica o commit no
histórico do GitHub) e diz **quem propôs**: uma estudante, o orientador ou, em alguns casos, o Claude (sempre com a
aprovação do orientador). As datas de reunião e os detalhes estão no diário de bordo e em [`docs/reunioes/`](docs/reunioes/).

| Reunião | Decisão da equipe | Alterações no repositório |
|---|---|---|
| 29/04/2026 ([registro](docs/reunioes/2026-04-29.md)) | Início: projeto novo das estudantes (não é continuação do Minerva); definir o foco; estudar câncer de mama; levantar as bases de mamografia do TCIA (orientação da coorientadora, **Profa. Ada**) | Anterior ao repositório |
| ~23/06/2026 ([registro](docs/reunioes/2026-06-23.md)) | Escrever e corrigir a especificação (prompt) da primeira versão do sistema, enviada ao Claude para escrever o código (trabalho da **Manuella**) | Base da primeira versão (21/09/2026) |
| 26/06/2026 ([registro](docs/reunioes/2026-06-26.md)) | Primeira etapa prática com os dados: baixar do TCIA uma amostra de 10% das pacientes do CBIS-DDSM, sorteadas por paciente (trabalho da **Emanuelle**, com apoio do Gemini) | Anterior ao repositório; código em [`docs/historico/`](docs/historico/LEIAME.md) |
| 25/08/2026 ([registro](docs/reunioes/2026-08-25.md)) | Desconfiar da acurácia acima de 90% do primeiro modelo, achar a causa (tipos de imagem misturados, inclusive máscaras) e refazer o treino do zero com a base completa: resultado menor e confiável (~68% patologia, 94% achado) (levantado pelo **orientador** em reunião com a equipe; conduzido por ele com apoio do Claude) | Pasta MARIA.2 do Drive; o script de treino é o mesmo enviado em 21/09/2026 (`a3b7416`) |
| _[data]_ | Classificar patologia e tipo de achado com modelos separados por tipo de imagem (recorte, mamografia completa, duas vistas), em vez de só detectar anomalias, porque dizer ao médico que tipo de lesão é ajuda mais do que apontar que algo está errado (justificativa da **Raquel**, [registro](docs/reunioes/2026-06-23.md)) | 21/09/2026: primeira versão (`Add files via upload`, `d4cd65b` e seguintes; [registro](docs/reunioes/2026-09-21.md), com a origem dos 70,87% do relatório) |
| 09–11/11/2026 ([registro](docs/reunioes/2026-11-09.md)) | MARIA 3.1, tentativa de melhorar a versão existente: escolher a pasta de exames e onde salvar o resultado; corrigir a planilha de saída (feita pelo **orientador**, com apoio do Claude pelo chat) | Não enviada ao GitHub; arquivos em [`docs/historico/`](docs/historico/LEIAME.md) |
| _[data]_ | Transformar o MARIA em ferramenta de **apoio à priorização** (não diagnóstico): probabilidade calibrada, incerteza, mapa de calor e aviso de imagem que não deve ser usada (prioridade com probabilidade calibrada: proposta da **Raquel**) | 19/11/2026: `Saída calibrada, incerteza, prioridade, qualidade, mapas de calor e versão do modelo` (`74d09c1`) |
| _[data]_ | Proteger dados de pacientes (LGPD) e analisar o desempenho por subgrupos (LGPD: proposta da **Raquel**) | 19/11/2026: `LGPD, subgrupos, calibração local e testes automatizados` (`cdc77cc`) |
| _[data]_ | Permitir que o radiologista marque a lesão na tela (proposta da **Raquel**) | 19/11/2026: `Marcação de lesões pelo radiologista na tela` (`707ae7e`) |
| _[data]_ | Receber exames direto do PACS do hospital (proposta do **orientador**) | 19/11/2026: `Integração com PACS: nó DICOM (C-STORE)` (`fe82b0a`) |
| _[data]_ | Planilha do médico mais simples, com o par CC/MLO definido pelo achado que o modelo prevê (proposta da **Manuella**) | 19/11/2026: `Planilha ...` (`b85f881`, `d47dba8`, `c894889`) |
| 19/11/2026 ([registro](docs/reunioes/2026-11-19.md)) | Dar ao modelo mais pistas no treino: formato e margem da lesão, tipo e distribuição das calcificações e sutileza como alvos auxiliares (proposta da **Emanuelle**) | 19/11/2026: `Patologia: adota o modelo treinado com atributos da lesão como alvos auxiliares` (`2552fbd`) |
| 19/11/2026 ([registro](docs/reunioes/2026-11-19.md)) | Partir de uma rede que já viu mamografias (Mammo-CLIP): a patologia já usava; passou a valer também para a densidade (proposta da **Emanuelle**) | 20/11/2026: `Densidade: adota o codificador do Mammo-CLIP` (`af4ed14`) |
| 19/11/2026 ([registro](docs/reunioes/2026-11-19.md)) | Treinar com mais dados (CDD-CESM) e validar em uma base externa de mamografia digital (CMMD), sem usá-la no treino (proposta da **Emanuelle**) | 20/11/2026: `Patologia: recorte treinado com CBIS + CDD-CESM...; validação externa no CMMD` (`569fe28`) |
| 20/11/2026 | Combinar o MARIA com o GMIC (NYU) na prioridade da mama (o orientador perguntou se valia trocar o detector pelo GMIC; o Claude propôs somar os dois, e o **orientador** aprovou) | 20/11/2026: `Prioridade da mama: híbrido GMIC (NYU, opcional) + MARIA` (`f0d4c8e`) |
| _[data]_ | Permitir retreino com anotações do usuário (proposta do **orientador**); o modo sombra, a medição e a calibração por mama, a fila de casos e o monitoramento foram propostos pelo Claude e aprovados pelo **orientador** (20/11/2026) | 20/11/2026: `Página Anotações e retreino...` (`784fbd3`) |
| _[data]_ | Ter um **painel** (dashboard) para usar o MARIA sem linha de comando: classificar, ver os resultados e as imagens, revisar e anotar (proposta do **Jadson**) | Painel já na linha de base de 19/11/2026 (`dbfd606`) |
| antes de 19/11/2026; lista organizada em 01/12/2026 ([registro](docs/reunioes/2026-12-01.md)) | Melhorias do painel: botão Classificar em destaque e ir para os resultados, barra de progresso por imagem, gráficos que abrem e recolhem, legenda e zoom nas imagens (ideias do **Jadson** e da **Manuella**, levadas pelo orientador ao Claude Code em 19/11) | 19–20/11/2026: `697f38f`, `6d5e40d`, `9fa2b18`; 24/12/2026: **`40b6cb0`**, escolher a pasta e abrir sozinho os resultados, **implementado e enviado pelo próprio Jadson** |
| _[data]_ (várias semanas) ([registro](docs/reunioes/2026-12-01.md)) | Montar o protótipo do MARIA num Raspberry Pi, da instalação do sistema à do MARIA 3.0 (trabalho do **Jadson**) | Fora do repositório |
| 03/12/2026 ([registro](docs/reunioes/2026-12-03.md)) | Histórico da paciente: uma "pasta" com os exames anteriores, porque a mamografia é exame de rotina (proposta da **Raquel**) | Em estudo (ainda não implementado) |

## A partir de agora

- Desde 24/12/2026, os estudantes também enviam alterações pelas próprias contas: o primeiro foi o **Jadson**
  (commit `40b6cb0`, melhorias do painel).
- As estudantes e o estudante passam a ser colaboradores do repositório e enviam alterações pelas próprias contas.
- Alterações decididas em reunião levam, no fim da mensagem do commit, os estudantes como coautores
  (`Co-authored-by: Nome <e-mail da conta no GitHub>`) e a data da reunião.
- Um resumo de cada reunião fica em [`docs/reunioes/`](docs/reunioes/) (modelo em
  [`docs/reunioes/MODELO.md`](docs/reunioes/MODELO.md)).

## Como citar

Use os dados do arquivo [`CITATION.cff`](CITATION.cff) (botão "Cite this repository" no GitHub).
