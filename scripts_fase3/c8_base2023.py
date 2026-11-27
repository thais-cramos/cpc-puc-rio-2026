"""C8 — Agrupamento por área com a base 2023 completa (CPC_2023.xlsx), comparado ao C2 da base de 3 ciclos.

Bases comparadas (sempre os 8 indicadores, StandardScaler, K-means, por área):
  C2_3ciclos  : base analítica (cursos com 2017, 2019 e 2023 completos) — o C2 atual
  C8a_2023    : todos os cursos presenciais com os 8 indicadores de 2023
  C8b_2023_10 : igual ao C8a, mas o modelo só é treinado e testado com cursos de >= 10 concluintes
                participantes; os cursos com < 10 são alocados depois ao grupo mais próximo
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")   # acentos e sinais no console do Windows
import itertools
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm, rankdata
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score, pairwise_distances
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

AREAS = {5710: "Engenharia Civil", 6208: "Engenharia de Produção", 21: "Arquitetura e Urbanismo",
         5902: "Engenharia Mecânica", 5806: "Engenharia Elétrica", 6307: "Engenharia Ambiental",
         6008: "Engenharia Química", 5814: "Engenharia de Controle e Automação"}
IND = ["Enade_2023", "IDD_2023", "Mestres_2023", "Doutores_2023", "Regime_Trabalho_2023",
       "Organizacao_Didatica_2023", "Infraestrutura_2023", "Oportunidades_2023"]
NOMES = ["ENADE", "IDD", "Mestres", "Doutores", "Regime", "Org. didática", "Infraestrutura", "Oportunidades"]
COLUNAS_INEP = {"Conceito Enade (Contínuo)": "Enade_2023", "Nota Padronizada - IDD": "IDD_2023",
                "Nota Padronizada - Mestres": "Mestres_2023", "Nota Padronizada - Doutores": "Doutores_2023",
                "Nota Padronizada - Regime de Trabalho": "Regime_Trabalho_2023",
                "Nota Padronizada - Organização Didático-Pedagógica": "Organizacao_Didatica_2023",
                "Nota Padronizada - Infraestrutura e Instalações Físicas": "Infraestrutura_2023",
                "Nota Padronizada - Oportunidade de Ampliação da Formação": "Oportunidades_2023",
                "CPC (Contínuo)": "CPC_2023", "Código da Área": "Area_2023",
                "Nº de Concluintes Participantes": "Participantes"}
BASES = ["C2_3ciclos", "C8a_2023", "C8b_2023_10"]
PROPORCOES, SEMENTES, TEST_SIZE = [0.4, 0.7, 1.0], list(range(42, 52)), 0.20
K_MAX, MIN_POR_GRUPO, LIMIAR_ARI, PUC, MIN_PART = 8, 10, 0.80, 528, 10
SAIDA = Path("resultados_c8_base2023"); SAIDA.mkdir(exist_ok=True)

# ---------- dados ----------
inep = pd.read_excel("dados/CPC_2023.xlsx", "CPC_2023")
inep.columns = inep.columns.str.strip()
inep = inep[inep["Código da Área"].isin(AREAS) & inep["Modalidade de Ensino"].eq("Educação Presencial")]
inep = inep.rename(columns=COLUNAS_INEP)
inep["Tipo"] = np.where(inep["Categoria Administrativa"].str.startswith("Pública"), "Pública", "Privada")
inep["Perfil"] = inep["Organização Acadêmica"].eq("Universidade") & inep["Categoria Administrativa"].eq("Comunitária/Confessional")
completo_2023 = inep.dropna(subset=IND).copy()

analitica = pd.read_csv("dados/processados/base_analitica_1907_cursos.csv", encoding="utf-8-sig")
analitica.columns = analitica.columns.str.replace(chr(0xFEFF), "", regex=False).str.strip()
analitica = analitica[analitica["Area_2023"].isin(AREAS)][["Código do Curso"]].merge(
    completo_2023.drop(columns="Area_2023").assign(Area_2023=completo_2023["Area_2023"]), on="Código do Curso")

dados_base = {"C2_3ciclos": analitica, "C8a_2023": completo_2023, "C8b_2023_10": completo_2023}

funil = pd.DataFrame({
    "Área": list(AREAS.values()),
    "Presenciais no CPC 2023": [int(inep["Area_2023"].eq(a).sum()) for a in AREAS],
    "Com os 8 indicadores (C8a)": [int(completo_2023["Area_2023"].eq(a).sum()) for a in AREAS],
    "Com >=10 participantes (treino C8b)": [int((completo_2023["Area_2023"].eq(a) & (completo_2023["Participantes"] >= MIN_PART)).sum()) for a in AREAS],
    "Base 3 ciclos (C2 atual)": [int(analitica["Area_2023"].eq(a).sum()) for a in AREAS],
    "Univ. comunitárias/confessionais": [int((completo_2023["Area_2023"].eq(a) & completo_2023["Perfil"]).sum()) for a in AREAS],
    "Participantes PUC-Rio": [int(completo_2023.loc[completo_2023["Area_2023"].eq(a) & completo_2023["Código da IES"].eq(PUC), "Participantes"].iloc[0]) for a in AREAS],
}, index=list(AREAS))


# ---------- funções (mesmas regras do notebook 09) ----------
def referencia_copula(X, semente):
    g = np.random.default_rng(semente); n, p = X.shape
    esc = np.column_stack([norm.ppf((rankdata(X[:, j]) - 0.5) / n) for j in range(p)])
    lat = g.multivariate_normal(np.zeros(p), np.corrcoef(esc, rowvar=False), size=n)
    u = norm.cdf(lat)
    return np.column_stack([np.quantile(X[:, j], u[:, j]) for j in range(p)])


def metricas(X, r):
    if len(np.unique(r)) < 2:
        return np.nan, np.nan
    return silhouette_score(X, r), davies_bouldin_score(X, r)


def avaliar(base, codigo):
    d = dados_base[base]
    d = d[d["Area_2023"].eq(codigo)].reset_index(drop=True)
    pos_puc = int(np.flatnonzero(d["Código da IES"].eq(PUC))[0])
    pool = np.flatnonzero(d["Participantes"] >= MIN_PART) if base == "C8b_2023_10" else np.arange(len(d))
    linhas, rot = [], {}
    for s in SEMENTES:
        tr, te = train_test_split(pool, test_size=TEST_SIZE, random_state=s)
        ordem = np.random.default_rng(s).permutation(tr)
        for prop in PROPORCOES:
            sub = ordem[:int(round(prop * len(ordem)))]
            esc = StandardScaler().fit(d.loc[sub, IND])
            Xs, Xt, Xa = (esc.transform(d.loc[i, IND]) for i in (sub, te, np.arange(len(d))))
            Xn = referencia_copula(Xs, s + 1000) if prop == 1.0 else None
            for k in range(2, K_MAX + 1):
                if len(sub) // k < MIN_POR_GRUPO:
                    break
                m = KMeans(n_clusters=k, random_state=s, n_init=10).fit(Xs)
                rt = m.predict(Xt); ra = m.predict(Xa)
                sil_tr, db_tr = metricas(Xs, m.labels_); sil_te, db_te = metricas(Xt, rt)
                lin = {"Base": base, "Area": codigo, "Proporcao": prop, "Semente": s, "K": k,
                       "N_treino": len(sub), "N_teste": len(te), "N_area": len(d), "Inercia": m.inertia_,
                       "Silhueta_treino": sil_tr, "Silhueta_teste": sil_te, "DB_treino": db_tr, "DB_teste": db_te}
                if Xn is not None:
                    lin["Silhueta_nula"] = metricas(Xn, KMeans(n_clusters=k, random_state=s, n_init=10).fit(Xn).labels_)[0]
                linhas.append(lin)
                rot.setdefault((prop, k), {})[s] = ra
    est = []
    for (prop, k), reps in rot.items():
        aris, jac = [], []
        for a, b in itertools.combinations(sorted(reps), 2):
            ra, rb = reps[a], reps[b]
            aris.append(adjusted_rand_score(ra, rb))
            pa = set(np.flatnonzero(ra == ra[pos_puc])) - {pos_puc}
            pb = set(np.flatnonzero(rb == rb[pos_puc])) - {pos_puc}
            jac.append(len(pa & pb) / len(pa | pb) if pa | pb else 1.0)
        est.append({"Base": base, "Area": codigo, "Proporcao": prop, "K": k,
                    "ARI_medio": np.mean(aris), "Jaccard_PUC": np.mean(jac)})
    return pd.DataFrame(linhas), pd.DataFrame(est)


res = Parallel(n_jobs=6)(delayed(avaliar)(b, a) for b in BASES for a in AREAS)
log = pd.concat([r[0] for r in res], ignore_index=True)
est = pd.concat([r[1] for r in res], ignore_index=True)
ch = ["Base", "Area", "Proporcao", "K"]
resumo = (log.groupby(ch).agg(Silhueta_treino=("Silhueta_treino", "mean"), Silhueta_teste=("Silhueta_teste", "mean"),
                               Silhueta_nula=("Silhueta_nula", "mean"), DB_treino=("DB_treino", "mean"),
                               DB_teste=("DB_teste", "mean"), Inercia=("Inercia", "mean"),
                               N_treino=("N_treino", "first"), N_teste=("N_teste", "first"), N_area=("N_area", "first"))
          .reset_index().merge(est, on=ch))
resumo["Ganho"] = resumo["Silhueta_treino"] - resumo["Silhueta_nula"]
resumo.insert(2, "Área", resumo["Area"].map(AREAS))

escolhas = []
for (b, a), t in resumo[resumo["Proporcao"] == 1.0].groupby(["Base", "Area"]):
    cand = t[t["ARI_medio"] >= LIMIAR_ARI]
    cand = cand if len(cand) else t
    escolhas.append(t.loc[cand["Ganho"].idxmax()])
escolhas = pd.DataFrame(escolhas).reset_index(drop=True)
k_de = escolhas.set_index(["Base", "Area"])["K"].astype(int)

# ---------- modelo final (semente 42) e diagnóstico da PUC-Rio ----------
diag, perfis, pares_de = [], [], {}
for b in BASES:
    for a in AREAS:
        d = dados_base[b]; d = d[d["Area_2023"].eq(a)].reset_index(drop=True)
        pos = int(np.flatnonzero(d["Código da IES"].eq(PUC))[0])
        pool = np.flatnonzero(d["Participantes"] >= MIN_PART) if b == "C8b_2023_10" else np.arange(len(d))
        tr, te = train_test_split(pool, test_size=TEST_SIZE, random_state=42)
        k = int(k_de[(b, a)])
        esc = StandardScaler().fit(d.loc[tr, IND])
        m = KMeans(n_clusters=k, random_state=42, n_init=20).fit(esc.transform(d.loc[tr, IND]))
        g = m.predict(esc.transform(d[IND]))
        outros = np.arange(len(d)) != pos
        pares = np.flatnonzero((g == g[pos]) & outros)
        pares_de[(b, a)] = set(d.loc[pares, "Código do Curso"])
        fora_pool = np.setdiff1d(np.arange(len(d)), pool)
        diag.append({"Base": b, "Area": a, "Área": AREAS[a], "K": k, "Cursos": len(d),
                     "Alocados sem treinar (<10 part.)": len(fora_pool) if b == "C8b_2023_10" else 0,
                     "Pares": len(pares), "% públicos nos pares": 100 * d.loc[pares, "Tipo"].eq("Pública").mean(),
                     "Pares univ. comunitárias": int(d.loc[pares, "Perfil"].sum()),
                     "% pares com <10 part.": 100 * (d.loc[pares, "Participantes"] < MIN_PART).mean(),
                     "Regime PUC − pares": d.loc[pos, "Regime_Trabalho_2023"] - d.loc[pares, "Regime_Trabalho_2023"].mean()})
        if b == "C8b_2023_10":
            grupos_ref = {"PUC-Rio": [pos], "Pares (todos)": pares,
                          "Pares públicos": pares[d.loc[pares, "Tipo"].eq("Pública").to_numpy()],
                          "Pares privados": pares[d.loc[pares, "Tipo"].eq("Privada").to_numpy()],
                          "Pares univ. comunitárias": pares[d.loc[pares, "Perfil"].to_numpy()],
                          "Área": np.flatnonzero(outros)}
            for nome, idx in grupos_ref.items():
                lin = {"Area": a, "Área": AREAS[a], "Grupo": nome, "N": len(idx)}
                lin.update(dict(zip(NOMES, d.loc[idx, IND].mean().round(2))) if len(idx) else {})
                perfis.append(lin)
diag = pd.DataFrame(diag)
perfis = pd.DataFrame(perfis)

# Os pares da PUC mudam? (Jaccard entre a base atual e as novas, nos cursos que estão nas duas)
comum = []
for a in AREAS:
    base_cursos = set(dados_base["C2_3ciclos"].loc[dados_base["C2_3ciclos"]["Area_2023"].eq(a), "Código do Curso"])
    p0 = pares_de[("C2_3ciclos", a)]
    for b in BASES[1:]:
        p1 = pares_de[(b, a)] & base_cursos
        comum.append({"Area": a, "Área": AREAS[a], "Base": b,
                      "Pares C2 mantidos (%)": 100 * len(p0 & p1) / len(p0),
                      "Jaccard pares (cursos comuns)": len(p0 & p1) / len(p0 | p1)})
comum = pd.DataFrame(comum)

opc = {"sep": ";", "decimal": ",", "index": False, "encoding": "utf-8-sig"}
funil.to_csv(SAIDA / "funil_bases.csv", **opc)
log.to_csv(SAIDA / "log_execucoes_c8.csv", **opc)
resumo.to_csv(SAIDA / "resumo_por_configuracao_c8.csv", **opc)
escolhas.to_csv(SAIDA / "k_escolhido_c8.csv", **opc)
diag.to_csv(SAIDA / "diagnostico_puc_c8.csv", **opc)
perfis.to_csv(SAIDA / "perfil_puc_pares_filtros_c8b.csv", **opc)
comum.to_csv(SAIDA / "pares_puc_c2_vs_c8.csv", **opc)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(funil.to_string(index=False))
print(escolhas.pivot_table(index="Área", columns="Base", values=["K", "Silhueta_teste", "Ganho", "ARI_medio", "Jaccard_PUC"]).round(3).to_string())
print(escolhas.pivot_table(index="Área", columns="Base", values=["DB_teste", "N_treino", "N_teste"]).round(2).to_string())
print(diag.drop(columns="Area").round(2).to_string(index=False))
print(comum.round(2).to_string(index=False))
print(perfis[perfis["Area"].isin([5710, 21, 6208])].to_string(index=False))
# ganho por K (100%) para ver se a forma da curva muda
print(resumo[(resumo.Proporcao == 1)].pivot_table(index=["Área", "K"], columns="Base", values="Ganho").round(3).to_string())
