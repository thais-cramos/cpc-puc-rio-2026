"""Perfil dos quatro grupos do cenário C2 (K = 4) nas três áreas aprofundadas, com o mesmo modelo final do
notebook 09 (padronização + K-means ajustados em 80% dos cursos, semente 42, n_init = 20; todos os cursos atribuídos).
Saída: resultados_fase3/perfil_grupos_C2.csv"""
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

AREAS = {5710: "Engenharia Civil", 6208: "Engenharia de Produção", 21: "Arquitetura e Urbanismo"}
IND = ["Enade_2023", "IDD_2023", "Mestres_2023", "Doutores_2023", "Regime_Trabalho_2023",
       "Organizacao_Didatica_2023", "Infraestrutura_2023", "Oportunidades_2023"]
base = pd.read_csv("dados/processados/base_analitica_1907_cursos.csv", encoding="utf-8-sig")
base.columns = base.columns.str.replace("﻿", "", regex=False).str.strip()
inep = (pd.read_csv("resultados/cpc_censo_2023.csv", sep=";", encoding="utf-8-sig",
                    usecols=["Código do Curso", "Categoria Administrativa"], low_memory=False).drop_duplicates("Código do Curso"))
base = base.merge(inep, on="Código do Curso", how="left", validate="one_to_one")
base["Pública"] = base["Categoria Administrativa"].str.startswith("Pública")

linhas = []
for cod, nome in AREAS.items():
    d = base[base["Area_2023"].eq(cod)].reset_index(drop=True)
    pos = int(np.flatnonzero(d["Código da IES"].eq(528))[0])
    tr, _ = train_test_split(np.arange(len(d)), test_size=0.2, random_state=42)
    m = Pipeline([("esc", StandardScaler()), ("km", KMeans(n_clusters=4, random_state=42, n_init=20))]).fit(d.loc[tr, IND])
    g = m.predict(d[IND])
    for k in range(4):
        s = d[g == k]
        linhas.append({"Área": nome, "Grupo": k, "PUC-Rio": bool(g[pos] == k), "Cursos": len(s),
                       "% públicas": 100 * s["Pública"].mean(), "CPC": s["CPC_2023"].mean(),
                       **{c.replace("_2023", ""): s[c].mean() for c in IND}})
p = pd.DataFrame(linhas).sort_values(["Área", "CPC"], ascending=[True, False])
p.to_csv("resultados_fase3/perfil_grupos_C2.csv", sep=";", decimal=",", index=False, encoding="utf-8-sig")
print(p.round(2).to_string(index=False))
