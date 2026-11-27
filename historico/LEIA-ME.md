# Histórico (fases 1 e 2 e versões anteriores)

Material mantido só como registro da evolução do trabalho. **Não é necessário para reproduzir o artigo**:
os resultados finais vêm dos notebooks e scripts da raiz do repositório (ver o README principal).

| Item | O que é |
|---|---|
| `01_` a `08_*.ipynb` | Notebooks das fases 1 e 2 (análise exploratória, primeiros cenários, diagnóstico por área, validação externa) |
| `resultados_notebook_05` a `_08`, `resultados_k`, `resultados_estabilidade`, `resultados_fase2` | Saídas desses notebooks |
| `resultados_hierarquico/` | Agrupamento hierárquico da fase 2 (método de Cabezas, Izbicki e Stern) |
| `resultados_censo_regime/`, `scripts_anteriores/` | Primeira versão do Random Forest e do k-NN da fase 3, depois substituída por `scripts_fase3/knn_referencias.py` e `rf_regime_esperado.py` |
| `dados_teste/` | Amostras pequenas usadas para testar o código |
| `resultados_etapa2/` | Versão anterior do plano de experimento e gráficos da etapa 2 |

Os notebooks e scripts usam caminhos relativos à raiz do repositório (`dados/...`). Para rodar algum deles,
copie-o para a raiz antes.
