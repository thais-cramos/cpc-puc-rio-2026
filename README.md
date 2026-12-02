# Com quem comparar? Diagnóstico dos cursos da PUC-Rio a partir dos indicadores do CPC 2023

Trabalho final da disciplina IND2622 — Ciência de Dados para Processos de Negócios (PUC-Rio, 2026).
Autora: Thaís da Costa Ramos.

## Pergunta

Com quem cada curso da PUC-Rio deve ser comparado dentro da sua área de avaliação, e em quais indicadores do
Conceito Preliminar de Curso (CPC) ele se diferencia desses pares?

## O que o projeto faz

1. **Agrupa os cursos por área** com K-means sobre os 8 indicadores do CPC 2023, em 8 cenários de dados (C1 a C8),
   com treino e teste repetidos em 10 divisões (sementes 42 a 51). O cenário é escolhido pelo ganho de silhueta sobre
   dados simulados sem grupos e pela estabilidade (ARI e Jaccard), e não só pela silhueta.
2. **Escolhe instituições de referência** com k-NN (`sklearn.neighbors.NearestNeighbors`): mesma área, mesmo grupo,
   privadas, com Regime de trabalho acima da média, e distância medida só no que a PUC-Rio não controla.
3. **Estima o Regime de trabalho esperado** com Random Forest a partir do perfil docente da instituição (Censo 2023),
   validado em 10 divisões com instituições inteiras no teste e comparado com a média e a regressão linear.
4. **Simula a meta**: quantos docentes horistas converter para chegar à média dos cursos privados da área.

Áreas aprofundadas: Engenharia Civil, Engenharia de Produção e Arquitetura e Urbanismo.

## Dados (públicos, Inep)

| Arquivo | Fonte |
|---|---|
| `dados/resultado_cpc_2017.csv`, `dados/resultados_cpc_2019.xlsx`, `dados/CPC_2023.xlsx` | Resultados do CPC — https://www.gov.br/inep/pt-br/areas-de-atuacao/pesquisas-estatisticas-e-indicadores/indicadores-de-qualidade-da-educacao-superior |
| `dados/microdados_censo_da_educacao_superior_2023.zip`, `dados/MICRODADOS_ED_SUP_IES_2023.CSV` | Microdados do Censo da Educação Superior 2023 — https://download.inep.gov.br/microdados/microdados_censo_da_educacao_superior_2023.zip |
| `scripts_fase3/painel_docentes_regime.py` (valores transcritos) | Painel estatístico do Censo da Educação Superior (Inep), página Docente |
| `dados/processados/base_analitica_1907_cursos.csv` | Base analítica gerada pelo pré-processamento |

## Estrutura do repositório

A raiz tem só o que gera os resultados do artigo; o material das fases 1 e 2 está em `historico/`.

```
cpc-puc-rio-2026/
├── README.md, requirements.txt
├── historico_preprocessamento_e_testes_ate_25_10.ipynb   pré-processamento: monta a base analítica
├── 09_agrupamento_por_area_MLflow_CPC2023.ipynb           agrupamento das 8 áreas (C1 a C7), escolha do K e do cenário
├── 10_treino_teste_por_configuracao_CPC2023.ipynb         treino × teste por configuração
├── 11_referencias_e_regime_3cursos_CPC2023.ipynb          3 áreas: Ward e McQuitty, referências e regime
├── dados/                       dados públicos do Inep (CPC 2017, 2019 e 2023 e Censo 2023)
│   └── processados/             base analítica (cursos com os 8 indicadores nos 3 ciclos)
├── scripts_fase3/               C8, k-NN, Random Forest, painel do Inep, simulação da meta,
│                                perfis dos grupos, figuras e registro no MLflow
├── resultados_etapa2/           PLANO DE EXPERIMENTO (planilha Excel, uma linha por execução)
├── resultados/                  base CPC × Censo 2023 usada pelos notebooks
├── resultados_notebook_09/      saídas dos notebooks 09 e 10 (métricas por K, escolhas, evolução 2017-2023)
├── resultados_notebook_11/      saídas do notebook 11
├── resultados_c8_base2023/      cenário C8 (base 2023 completa)
├── resultados_fase3/            referências do k-NN, Random Forest, painel do Inep, meta, perfis dos grupos
│                                e grupos_C2_3areas.xlsx (quais cursos e instituições estão em cada grupo do C2)
│   └── apresentacao/            gráficos da apresentação (alguns também no artigo)
├── diagramas/                   modelos conceituais (UML e BPMN) e figuras do artigo
├── mlflow_cpc.db, mlartifacts/  registro dos experimentos no MLflow (parâmetros, métricas e modelos)
└── historico/                   fases 1 e 2 e versões anteriores (ver historico/LEIA-ME.md)
```

### Plano de experimento

`resultados_etapa2/Plano_Experimento_Agrupamento_CPC2023.xlsx` documenta todo o experimento:

| Aba | Conteúdo |
|---|---|
| Leia-me | Objetivo, estrutura das abas, legenda, cenários, métricas e regra de escolha do K |
| Pré-processamento | Seleção da base, divisão treino/teste e escalonamento |
| K-means | Execuções principais: 8 áreas × cenários C1 a C7 × 40%, 70% e 100% do treino, mais a sensibilidade de escalonadores |
| K-medoids, Ward | Execuções da análise de sensibilidade de algoritmo (C2 e C5) |
| K-means C8 (base 2023) | Execuções do cenário C8 |
| Métricas por K | Silhueta, Davies-Bouldin, inércia, ARI, Jaccard e ganho para cada K de 2 a 8 (1.434 configurações) |
| Robustez e Regime, Hierárquico (artigo), Hierárquico treino-teste | Concordância C2 × C5 e comparação com Ward e McQuitty |
| Referências e Regime, k-NN e RF treino-teste | Resultados do k-NN e do Random Forest em treino e teste |

Cada execução é repetida em 10 divisões treino/teste (80/20, sementes 42 a 51); as métricas de cada divisão também
estão no MLflow.

## Como reproduzir

1. Clonar o repositório e instalar as bibliotecas:

   ```
   git clone https://github.com/thais-cramos/cpc-puc-rio-2026.git
   cd cpc-puc-rio-2026
   pip install -r requirements.txt
   ```

2. Rodar os notebooks na ordem da tabela abaixo (no Jupyter ou no VS Code), a partir da raiz do repositório.
   Os dados já estão em `dados/`; o notebook de pré-processamento recria a base analítica, e o notebook 09
   refaz o experimento de agrupamento das 8 áreas (as 10 divisões, os K de 2 a 8 e o registro no MLflow).
3. Rodar os scripts da fase 3 na ordem indicada abaixo, também a partir da raiz.
4. Conferir os resultados nas pastas `resultados_*`, no plano de experimento e no MLflow (seção abaixo).

As sementes são fixas (42 a 51 nas divisões e 42 nos modelos finais), então os números do artigo se repetem.
O script do C8, por exemplo, foi rodado de novo numa pasta limpa e gerou arquivos idênticos aos do repositório.

## Ordem de execução

Notebooks (na raiz):

| Ordem | Arquivo | Conteúdo |
|---|---|---|
| 1 | `historico_preprocessamento_e_testes_ate_25_10.ipynb` | Pré-processamento e montagem da base analítica |
| 2 | `09_agrupamento_por_area_MLflow_CPC2023.ipynb` | Agrupamento das 8 áreas (C1 a C7, 3 tamanhos de treino, sensibilidade), registro no MLflow |
| 3 | `10_treino_teste_por_configuracao_CPC2023.ipynb` | Treino × teste por configuração |
| 4 | `11_referencias_e_regime_3cursos_CPC2023.ipynb` | Ward e McQuitty, referências e regime nas 3 áreas |

Scripts da fase 3 (pasta `scripts_fase3/`, rodar a partir da raiz do repositório):

```
python scripts_fase3/c8_base2023.py            # cenário C8: base 2023 completa × base de 3 ciclos
python scripts_fase3/c8_graficos.py            # gráficos do C8
python scripts_fase3/knn_referencias.py        # k-NN: referências e estabilidade (MLflow)
python scripts_fase3/rf_regime_esperado.py     # Random Forest: regime esperado e resíduo (MLflow)
python scripts_fase3/painel_docentes_regime.py # composição docente do painel do Inep
python scripts_fase3/numeros_apresentacao.py   # diferenças para os pares, C2 × C5 e simulação da meta
python scripts_fase3/funil_knn.py              # funil do critério do k-NN
python scripts_fase3/regime_por_curso.py       # planilha do regime por curso
python scripts_fase3/graficos_apresentacao.py  # gráficos da apresentação
python scripts_fase3/perfil_grupos_C2.py       # perfil dos 4 grupos do C2 nas 3 áreas (tabela do artigo)
python scripts_fase3/grupos_C2_excel.py        # Excel com os cursos e instituições de cada grupo do C2 (3 áreas)
python scripts_fase3/figura_evolucao_ciclos.py # evolução 2017-2019-2023 do CPC e do regime (figura do artigo)
```

`perfil_grupos_C2.py` refaz o modelo final do C2 do notebook 09 a partir da base analítica; `figura_evolucao_ciclos.py`
usa a saída do notebook 09 (`resultados_notebook_09/evolucao_2017_2023.csv`).
`exporta_repositorio.py` só serve para copiar o projeto para este repositório.

## MLflow

Os experimentos estão em `mlflow_cpc.db` (agrupamento por área, k-NN e Random Forest, com uma execução por divisão)
e `mlartifacts/`. Para ver:

```
mlflow ui --backend-store-uri sqlite:///mlflow_cpc.db
```

Ao rodar os scripts de novo, novas execuções são registradas no mesmo banco.

## Ambiente

Python 3.14. Bibliotecas em `requirements.txt` (`pip install -r requirements.txt`).

## Uso de IA

Utilizou-se assistente de IA (Claude) como apoio na programação dos scripts.
