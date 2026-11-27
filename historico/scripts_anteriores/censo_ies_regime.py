"""Versão anterior (fase 3, antes de knn_referencias.py e rf_regime_esperado.py). Mantida só como registro;
os resultados finais vêm dos scripts de scripts_fase3/. Rodar a partir da raiz do repositório."""
"""Censo da Educação Superior 2023 (IES) × nota de Regime dos cursos: PUC-Rio e pares privados do C2.

1. Perfil docente da IES (Censo) da PUC-Rio e dos pares privados do mesmo grupo C2, por área
2. Random Forest: perfil docente da IES -> % de docentes não horistas do curso (nota bruta de Regime),
   validação agrupada por IES; resíduo da PUC-Rio = o curso declara mais ou menos do que a IES sugere?
3. kNN: entre os pares privados, as IES mais parecidas com a PUC-Rio (exceto no regime) e com Regime alto
"""
from pathlib import Path
import sys
sys.stdout.reconfigure(encoding="utf-8")   # acentos e sinais no console do Windows
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold, cross_val_predict, train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

AREAS = {5710: "Engenharia Civil", 6208: "Engenharia de Produção", 21: "Arquitetura e Urbanismo",
         5902: "Engenharia Mecânica", 5806: "Engenharia Elétrica", 6307: "Engenharia Ambiental",
         6008: "Engenharia Química", 5814: "Engenharia de Controle e Automação"}
IND = ["Enade_2023", "IDD_2023", "Mestres_2023", "Doutores_2023", "Regime_Trabalho_2023",
       "Organizacao_Didatica_2023", "Infraestrutura_2023", "Oportunidades_2023"]
PUC = 528
SAIDA = Path("resultados_censo_regime"); SAIDA.mkdir(exist_ok=True)

# ---------- Censo IES 2023: perfil docente da instituição ----------
ies = pd.read_csv("dados/MICRODADOS_ED_SUP_IES_2023.CSV", sep=";", encoding="latin1", low_memory=False)
ies = ies[ies["QT_DOC_EXE"] > 0].copy()
n = ies["QT_DOC_EXE"]
ies = ies.assign(**{
    "IES % integral": 100 * ies["QT_DOC_EX_INT"] / n,
    "IES % dedicação exclusiva": 100 * ies["QT_DOC_EX_INT_DE"] / n,
    "IES % parcial": 100 * ies["QT_DOC_EX_PARC"] / n,
    "IES % horista": 100 * ies["QT_DOC_EX_HOR"] / n,
    "IES % não horista": 100 * (ies["QT_DOC_EX_INT"] + ies["QT_DOC_EX_PARC"]) / n,
    "IES % doutores": 100 * ies["QT_DOC_EX_DOUT"] / n,
    "IES % mestres": 100 * ies["QT_DOC_EX_MEST"] / n,
    "IES % 60+ anos": 100 * ies["QT_DOC_EX_60_MAIS"] / n,
    "IES docentes (log)": np.log10(n),
    "IES docentes": n,
    "IES técnicos por docente": ies["QT_TEC_TOTAL"] / n,
    "Universidade": ies["TP_ORGANIZACAO_ACADEMICA"].eq(1).astype(int),
    "Comunitária": ies["IN_COMUNITARIA"].fillna(0).astype(int),
    "Sem fins lucrativos": ies["TP_CATEGORIA_ADMINISTRATIVA"].eq(5).astype(int),
    "Capital": ies["IN_CAPITAL_IES"].fillna(0).astype(int),
})
PERFIL = ["IES % integral", "IES % dedicação exclusiva", "IES % parcial", "IES % horista", "IES % doutores",
          "IES % mestres", "IES % 60+ anos", "IES docentes"]
FEATS = ["IES % integral", "IES % dedicação exclusiva", "IES % parcial", "IES % doutores", "IES % mestres",
         "IES % 60+ anos", "IES docentes (log)", "IES técnicos por docente", "Universidade", "Comunitária",
         "Sem fins lucrativos", "Capital"]
ies_cols = ies.set_index("CO_IES")[["NO_IES", "SG_IES", "SG_UF_IES"] + PERFIL + ["IES % não horista"] + FEATS[6:]]
ies_cols = ies_cols.loc[:, ~ies_cols.columns.duplicated()]

# ---------- cursos do CPC 2023 (presenciais, 8 áreas) ----------
cpc = pd.read_excel("dados/CPC_2023.xlsx", "CPC_2023"); cpc.columns = cpc.columns.str.strip()
cpc = cpc[cpc["Código da Área"].isin(AREAS) & cpc["Modalidade de Ensino"].eq("Educação Presencial")]
cpc = cpc.rename(columns={"Nota Bruta – Regime de Trabalho": "Curso % não horista",
                          "Nota Padronizada - Regime de Trabalho": "Curso nota Regime"})
cpc["Curso % não horista"] *= 100
cpc["Privada"] = ~cpc["Categoria Administrativa"].str.startswith("Pública")
cursos = cpc.merge(ies_cols, left_on="Código da IES", right_index=True, how="inner")
cursos["Gap curso − IES (p.p.)"] = cursos["Curso % não horista"] - cursos["IES % não horista"]

# ---------- grupos C2 (modelo final do notebook 09) ----------
base = pd.read_csv("dados/processados/base_analitica_1907_cursos.csv", encoding="utf-8-sig")
base.columns = base.columns.str.replace(chr(0xFEFF), "", regex=False).str.strip()
k_de = pd.read_csv("resultados_notebook_09/k_escolhido_por_area.csv", sep=";", decimal=",") \
         .query("Cenario == 'C2_8IND'").set_index("Area")["K_escolhido"]
grupo_puc = {}
for a in AREAS:
    d = base[base["Area_2023"] == a].reset_index(drop=True)
    tr, _ = train_test_split(np.arange(len(d)), test_size=0.2, random_state=42)
    m = Pipeline([("e", StandardScaler()), ("k", KMeans(n_clusters=int(k_de[a]), random_state=42, n_init=20))]).fit(d.loc[tr, IND])
    g = m.predict(d[IND]); gp = g[d["Código da IES"].eq(PUC).to_numpy()][0]
    grupo_puc[a] = set(d.loc[g == gp, "Código do Curso"])
cursos["Par C2 da PUC"] = [c in grupo_puc[a] for c, a in zip(cursos["Código do Curso"], cursos["Código da Área"])]
eh_puc = cursos["Código da IES"].eq(PUC)

# ---------- 1. PUC-Rio × pares privados do grupo: perfil docente ----------
COMP = ["Curso % não horista", "Curso nota Regime", "IES % não horista", "IES % integral", "IES % parcial",
        "IES % horista", "IES % doutores", "IES % 60+ anos", "IES docentes", "Gap curso − IES (p.p.)"]
comp = []
for a, nome in AREAS.items():
    na = cursos["Código da Área"].eq(a)
    p = cursos[na & eh_puc][COMP].iloc[0]
    pares = cursos[na & cursos["Par C2 da PUC"] & cursos["Privada"] & ~eh_puc]
    comp.append({"Área": nome, "Quem": "PUC-Rio", "N": 1, **p.round(1).to_dict()})
    comp.append({"Área": nome, "Quem": "Pares privados (C2)", "N": len(pares), **pares[COMP].median().round(1).to_dict()})
comp = pd.DataFrame(comp)

# ---------- 2. Random Forest: IES -> % não horista do curso (cursos privados, sem a PUC no treino) ----------
priv = cursos[cursos["Privada"]].dropna(subset=FEATS + ["Curso % não horista"]).reset_index(drop=True)
treino = priv[priv["Código da IES"] != PUC].reset_index(drop=True)
X, y, grupos_ies = treino[FEATS], treino["Curso % não horista"], treino["Código da IES"]
rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=5, random_state=42, n_jobs=-1)
pred_cv = cross_val_predict(rf, X, y, groups=grupos_ies, cv=GroupKFold(n_splits=5))
r2, mae = r2_score(y, pred_cv), mean_absolute_error(y, pred_cv)
# referência: só o % não horista da IES
r2_base = r2_score(y, np.clip(treino["IES % não horista"], 0, 100))
rf.fit(X, y)
imp = permutation_importance(rf, X, y, n_repeats=20, random_state=42, n_jobs=-1)
importancia = pd.Series(imp.importances_mean, index=FEATS).sort_values(ascending=False)
treino["Resíduo (real − previsto)"] = y - pred_cv
puc_c = priv[priv["Código da IES"] == PUC].copy()
puc_c["Previsto pelo perfil da IES"] = rf.predict(puc_c[FEATS])
puc_c["Resíduo (real − previsto)"] = puc_c["Curso % não horista"] - puc_c["Previsto pelo perfil da IES"]
puc_c["Percentil do resíduo"] = [100 * (treino["Resíduo (real − previsto)"] < r).mean() for r in puc_c["Resíduo (real − previsto)"]]
puc_res = puc_c[["Área de Avaliação", "Curso % não horista", "Previsto pelo perfil da IES",
                 "Resíduo (real − previsto)", "Percentil do resíduo", "IES % não horista"]]

# ---------- 3. kNN: IES privadas do grupo parecidas com a PUC-Rio (sem usar regime) e com Regime melhor ----------
KNN = ["IES % doutores", "IES % mestres", "IES % 60+ anos", "IES docentes (log)", "Universidade", "Comunitária",
       "Sem fins lucrativos", "Curso_ENADE", "Curso_IDD"]
bench = []
for a, nome in AREAS.items():
    na = cursos["Código da Área"].eq(a)
    cand = cursos[na & cursos["Par C2 da PUC"] & cursos["Privada"] & ~eh_puc].copy()
    alvo = cursos[na & eh_puc].copy()
    for t in (cand, alvo):
        t["Curso_ENADE"], t["Curso_IDD"] = t["Conceito Enade (Contínuo)"], t["Nota Padronizada - IDD"]
    cand = cand.dropna(subset=KNN)
    if len(cand) < 3:
        continue
    esc = StandardScaler().fit(cand[KNN])
    nn = NearestNeighbors(n_neighbors=min(5, len(cand))).fit(esc.transform(cand[KNN]))
    dist, idx = nn.kneighbors(esc.transform(alvo[KNN]))
    viz = cand.iloc[idx[0]].assign(Distância=dist[0])
    for _, v in viz.iterrows():
        bench.append({"Área": nome, "IES": v["NO_IES"], "Sigla": v["SG_IES"], "UF": v["SG_UF_IES"],
                      "Distância": round(v["Distância"], 2), "Curso % não horista": round(v["Curso % não horista"], 1),
                      "Curso nota Regime": v["Curso nota Regime"], "IES % não horista": round(v["IES % não horista"], 1),
                      "IES % doutores": round(v["IES % doutores"], 1), "IES docentes": int(v["IES docentes"]),
                      "Comunitária": v["Comunitária"]})
bench = pd.DataFrame(bench)

opc = {"sep": ";", "decimal": ",", "index": False, "encoding": "utf-8-sig"}
comp.to_csv(SAIDA / "puc_vs_pares_privados_censo.csv", **opc)
puc_res.to_csv(SAIDA / "puc_residuo_modelo_rf.csv", **opc)
importancia.rename("Importância (queda no R²)").to_csv(SAIDA / "importancia_variaveis_rf.csv", sep=";", decimal=",", encoding="utf-8-sig")
bench.to_csv(SAIDA / "benchmark_knn_pares_privados.csv", **opc)
treino.to_csv(SAIDA / "base_modelo_cursos_privados.csv", **opc)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 45)
print("PUC-Rio IES:", ies_cols.loc[PUC, PERFIL + ["IES % não horista"]].round(1).to_dict())
print(comp.to_string(index=False))
print(f"\nRF: {len(treino)} cursos privados, {treino['Código da IES'].nunique()} IES | R2 CV agrupada={r2:.3f} MAE={mae:.1f} p.p. | R2 só %IES={r2_base:.3f}")
print(importancia.round(3).to_string())
print(puc_res.round(1).to_string(index=False))
print(bench.to_string(index=False))
