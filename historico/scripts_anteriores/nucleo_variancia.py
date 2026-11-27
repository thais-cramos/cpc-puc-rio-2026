"""Versão anterior (fase 3, antes de knn_referencias.py e rf_regime_esperado.py). Mantida só como registro;
os resultados finais vêm dos scripts de scripts_fase3/. Rodar a partir da raiz do repositório."""
"""(1) Núcleo estável de pares da PUC-Rio: cursos que são pares no C2, no C5 e no C8b.
(2) Decomposição de variância do % de não horistas do curso: entre IES × dentro da IES (modelo multinível)."""
from pathlib import Path
import sys
sys.stdout.reconfigure(encoding="utf-8")   # acentos e sinais no console do Windows
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

AREAS = {5710: "Engenharia Civil", 6208: "Engenharia de Produção", 21: "Arquitetura e Urbanismo",
         5902: "Engenharia Mecânica", 5806: "Engenharia Elétrica", 6307: "Engenharia Ambiental",
         6008: "Engenharia Química", 5814: "Engenharia de Controle e Automação"}
IND = ["Enade_2023", "IDD_2023", "Mestres_2023", "Doutores_2023", "Regime_Trabalho_2023",
       "Organizacao_Didatica_2023", "Infraestrutura_2023", "Oportunidades_2023"]
IND5 = [c for c in IND if c != "Regime_Trabalho_2023"]
COL = {"Conceito Enade (Contínuo)": "Enade_2023", "Nota Padronizada - IDD": "IDD_2023",
       "Nota Padronizada - Mestres": "Mestres_2023", "Nota Padronizada - Doutores": "Doutores_2023",
       "Nota Padronizada - Regime de Trabalho": "Regime_Trabalho_2023",
       "Nota Padronizada - Organização Didático-Pedagógica": "Organizacao_Didatica_2023",
       "Nota Padronizada - Infraestrutura e Instalações Físicas": "Infraestrutura_2023",
       "Nota Padronizada - Oportunidade de Ampliação da Formação": "Oportunidades_2023",
       "Código da Área": "Area_2023", "Nº de Concluintes Participantes": "Participantes",
       "Nota Bruta – Regime de Trabalho": "Pct_nao_horista"}
PUC = 528
SAIDA = Path("resultados_censo_regime")

inep = pd.read_excel("dados/CPC_2023.xlsx", "CPC_2023"); inep.columns = inep.columns.str.strip()
inep = inep[inep["Código da Área"].isin(AREAS) & inep["Modalidade de Ensino"].eq("Educação Presencial")].rename(columns=COL)
inep["Privada"] = ~inep["Categoria Administrativa"].str.startswith("Pública")
c2023 = inep.dropna(subset=IND).reset_index(drop=True)
base = pd.read_csv("dados/processados/base_analitica_1907_cursos.csv", encoding="utf-8-sig")
base.columns = base.columns.str.replace(chr(0xFEFF), "", regex=False).str.strip()
analitica = c2023[c2023["Código do Curso"].isin(base["Código do Curso"])]
ks = pd.read_csv("resultados_notebook_09/k_escolhido_por_area.csv", sep=";", decimal=",").set_index(["Area", "Cenario"])["K_escolhido"]
k8 = pd.read_csv("resultados_c8_base2023/k_escolhido_c8.csv", sep=";", decimal=",").set_index(["Base", "Area"])["K"]


def pares(d, cols, k, pool=None):
    d = d.reset_index(drop=True)
    pool = np.arange(len(d)) if pool is None else pool
    tr, _ = train_test_split(pool, test_size=0.2, random_state=42)
    m = Pipeline([("e", StandardScaler()), ("k", KMeans(n_clusters=int(k), random_state=42, n_init=20))]).fit(d.loc[tr, cols])
    g = m.predict(d[cols]); pos = int(np.flatnonzero(d["Código da IES"].eq(PUC))[0])
    return set(d.loc[(g == g[pos]) & (np.arange(len(d)) != pos), "Código do Curso"])


nucleo_lin, resumo = [], []
for a, nome in AREAS.items():
    da, d8 = analitica[analitica["Area_2023"] == a], c2023[c2023["Area_2023"] == a].reset_index(drop=True)
    p2 = pares(da, IND, ks[(a, "C2_8IND")])
    p5 = pares(da, IND5, ks[(a, "C5_SEM_REGIME")])
    p8 = pares(d8, IND, k8[("C8b_2023_10", a)], np.flatnonzero(d8["Participantes"] >= 10)) & set(da["Código do Curso"])
    nuc = p2 & p5 & p8
    info = da.set_index("Código do Curso")
    for c in nuc:
        r = info.loc[c]
        nucleo_lin.append({"Área": nome, "Código do Curso": c, "IES": r["Nome da IES"], "Sigla": r["Sigla da IES"],
                           "UF": r["Sigla da UF"], "Categoria": r["Categoria Administrativa"],
                           "Organização": r["Organização Acadêmica"], "ENADE": r["Enade_2023"], "IDD": r["IDD_2023"],
                           "Regime": r["Regime_Trabalho_2023"], "% não horista": 100 * r["Pct_nao_horista"]})
    sub = info.loc[list(nuc)] if nuc else info.iloc[:0]
    resumo.append({"Área": nome, "Pares C2": len(p2), "Pares C5": len(p5), "Pares C8b (cursos da base)": len(p8),
                   "Núcleo estável": len(nuc), "% do C2 no núcleo": 100 * len(nuc) / len(p2),
                   "Núcleo privados": int(sub["Privada"].sum()),
                   "Núcleo univ. comunitárias": int((sub["Categoria Administrativa"].eq("Comunitária/Confessional")
                                                     & sub["Organização Acadêmica"].eq("Universidade")).sum())})
nucleo = pd.DataFrame(nucleo_lin).sort_values(["Área", "ENADE"], ascending=[True, False])
resumo = pd.DataFrame(resumo)

# ---------- (2) decomposição de variância: % não horista do curso ----------
v = inep.dropna(subset=["Pct_nao_horista"]).copy()
v["y"] = 100 * v["Pct_nao_horista"]; v["ies"] = v["Código da IES"].astype(str); v["area"] = v["Area_2023"].astype(str)
def anova_icc(dd):
    """ICC(1) por ANOVA de um fator (IES), após descontar a média de cada área (efeito fixo de área)."""
    e = dd["y"] - dd.groupby("area")["y"].transform("mean")
    g = dd["ies"]; nj = g.value_counts(); J, N = len(nj), len(dd)
    mj = e.groupby(g).mean(); grand = e.mean()
    ssb = (nj * (mj - grand) ** 2).sum(); ssw = ((e - g.map(mj)) ** 2).sum()
    msb, msw = ssb / (J - 1), ssw / (N - J)
    n0 = (N - (nj ** 2).sum() / N) / (J - 1)
    var_b = max((msb - msw) / n0, 0.0)
    blup = var_b / (var_b + msw / nj) * (mj - grand)       # efeito estimado de cada IES (encolhido)
    return var_b, msw, blup


dec = []
for rotulo, dd in [("Todos os cursos", v), ("Só privados", v[v["Privada"]]), ("Só públicos", v[~v["Privada"]])]:
    var_ies, var_res, blup = anova_icc(dd)
    dec.append({"Recorte": rotulo, "Cursos": len(dd), "IES": dd["ies"].nunique(),
                "IES com 2+ cursos": int((dd.groupby("ies").size() >= 2).sum()),
                "Variância entre IES": var_ies, "Variância dentro da IES (entre cursos)": var_res,
                "% explicado pela IES (ICC)": 100 * var_ies / (var_ies + var_res)})
    if rotulo == "Só privados":
        efeito_puc = blup.get(str(PUC))
dec = pd.DataFrame(dec)
puc = v[v["Código da IES"] == PUC][["Área de Avaliação", "y"]]
desvio_puc = puc["y"].std()

opc = {"sep": ";", "decimal": ",", "index": False, "encoding": "utf-8-sig"}
nucleo.to_csv(SAIDA / "nucleo_estavel_pares_puc.csv", **opc)
resumo.to_csv(SAIDA / "nucleo_estavel_resumo.csv", **opc)
dec.to_csv(SAIDA / "decomposicao_variancia_regime.csv", **opc)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20); pd.set_option("display.max_colwidth", 40)
print(resumo.round(1).to_string(index=False))
print(nucleo[nucleo["Área"].isin(["Engenharia Civil", "Arquitetura e Urbanismo", "Engenharia de Produção"])]
      .groupby("Área").head(8).round(2).to_string(index=False))
print(nucleo.groupby("Área")["Categoria"].value_counts().unstack(fill_value=0).to_string())
print(dec.round(1).to_string(index=False))
print("Efeito aleatório da PUC-Rio (privados, p.p.):", None if efeito_puc is None else round(float(efeito_puc), 1))
print("PUC-Rio cursos:", puc.round(1).to_dict("records"), "| desvio entre cursos PUC:", round(desvio_puc, 1))
