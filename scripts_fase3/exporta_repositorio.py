"""Copia o projeto para a pasta local do repositório GitHub, sem o artigo, as apresentações e os rascunhos.
O material das fases 1 e 2 e as versões anteriores vão para historico/, para a raiz ficar só com o que gera o artigo.
Uso (na pasta do projeto): python scripts_fase3/exporta_repositorio.py C:\\Users\\<usuario>\\Documents\\GitHub\\cpc-puc-rio-2026
A pasta de destino guarda o .git; o script só substitui os arquivos do projeto."""
import shutil, sys
from pathlib import Path

ORIGEM = Path(".").resolve()
DESTINO = Path(sys.argv[1]).resolve()
FORA_PASTAS = {"artigo", "entrega_final", "__pycache__", ".ipynb_checkpoints", ".git"}
FORA_ARQUIVOS = {"experimentos_clustering_por_area.ipynb",
                 "PPT_atualizado_visao_geral.png", "prototipo_treino_teste_Civil.png"}
FORA_EXT = {".pptx", ".ppt", ".docx", ".doc", ".pdf", ".tmp"}

# Fases 1 e 2 e versões anteriores: vão para historico/ (primeira parte do caminho)
HISTORICO = {
    "01_analise_exploratoria.ipynb", "03_diagnostico_experimentos_CPC2023.ipynb",
    "04_influencia_de_k_na_silhueta_CPC2023.ipynb", "05_roteiro_comparativo_agrupamentos_CPC2023.ipynb",
    "05_1_roteiro_comparativo_agrupamentos_CPC2023.ipynb", "05_2_validacao_final_C2_C3_CPC2023.ipynb",
    "06_diagnostico_PUCRio_por_area_CPC2023_REVISADO.ipynb", "07_sintese_diagnosticos_PUCRio_CPC2023.ipynb",
    "08_validacao_externa_e_algoritmos_CPC2023.ipynb",
    "resultados_notebook_05", "resultados_notebook_05_1", "resultados_notebook_05_2", "resultados_notebook_06",
    "resultados_notebook_07", "resultados_notebook_08", "resultados_k", "resultados_hierarquico",
    "resultados_estabilidade", "resultados_fase2", "resultados_censo_regime",
}
PLANO = "Plano_Experimento_Agrupamento_CPC2023.xlsx"

LEIA_ME = """# Histórico (fases 1 e 2 e versões anteriores)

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
"""


def entra(p: Path) -> bool:
    rel = p.relative_to(ORIGEM)
    if any(parte in FORA_PASTAS for parte in rel.parts):
        return False
    return not (p.name in FORA_ARQUIVOS or p.suffix.lower() in FORA_EXT or p.name.startswith("~$"))


def destino(rel: Path) -> Path:
    partes = rel.parts
    if partes[0] in HISTORICO:
        return Path("historico", *partes)
    if partes[:2] == ("dados", "teste"):
        return Path("historico", "dados_teste", *partes[2:])
    if partes[:2] == ("scripts_fase3", "anteriores"):
        return Path("historico", "scripts_anteriores", *partes[2:])
    if partes[0] == "resultados_etapa2" and rel.name != PLANO:
        return Path("historico", *partes)
    return rel


DESTINO.mkdir(parents=True, exist_ok=True)
for item in DESTINO.iterdir():                     # limpa a cópia anterior, preservando o .git e os arquivos do repositório
    if item.name in {".git", "README.md", ".gitignore", "requirements.txt", "LICENSE"}:
        continue
    shutil.rmtree(item) if item.is_dir() else item.unlink()
n = mb = 0
for p in ORIGEM.rglob("*"):
    if p.is_file() and entra(p):
        alvo = DESTINO / destino(p.relative_to(ORIGEM))
        alvo.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, alvo); n += 1; mb += p.stat().st_size / 2**20
(DESTINO / "historico").mkdir(exist_ok=True)
(DESTINO / "historico" / "LEIA-ME.md").write_text(LEIA_ME, encoding="utf-8")
print(f"{n} arquivos copiados ({mb:.0f} MB) para {DESTINO}")
