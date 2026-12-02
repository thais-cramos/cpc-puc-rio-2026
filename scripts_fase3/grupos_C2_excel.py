"""Excel com os cursos e instituições de cada um dos 4 grupos do cenário C2 (K = 4) nas três áreas aprofundadas.
Mesmo modelo final do notebook 09 e de perfil_grupos_C2.py (padronização + K-means ajustados em 80% dos cursos,
semente 42, n_init = 20; todos os cursos atribuídos). Letras A a D como na Tabela 3 do artigo.
Saída: resultados_fase3/grupos_C2_3areas.xlsx"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

AREAS = {5710: ("Engenharia Civil", "Civil"), 6208: ("Engenharia de Produção", "Produção"),
         21: ("Arquitetura e Urbanismo", "Arquitetura")}
IND = ["Enade_2023", "IDD_2023", "Mestres_2023", "Doutores_2023", "Regime_Trabalho_2023",
       "Organizacao_Didatica_2023", "Infraestrutura_2023", "Oportunidades_2023"]
NOMES = ["Enade", "IDD", "Mestres", "Doutores", "Regime", "Org. didático-pedag.", "Infraestrutura", "Oportunidades"]
PERFIS = {"A": "Majoritariamente públicos; maiores notas no Enade, IDD, doutores e regime; pior percepção discente",
          "B": "Quase todos privados; Enade intermediário; melhor percepção discente",
          "C": "Privados; titulação e regime razoáveis; menor desempenho dos estudantes (Enade e IDD)",
          "D": "Menores proporções de mestres e doutores e menor regime de trabalho"}

base = pd.read_csv("dados/processados/base_analitica_1907_cursos.csv", encoding="utf-8-sig")
base.columns = base.columns.str.replace("﻿", "", regex=False).str.strip()
cad = (pd.read_csv("resultados/cpc_censo_2023.csv", sep=";", encoding="utf-8-sig", low_memory=False,
                   usecols=["Código do Curso", "Nome da IES", "Sigla da IES", "Organização Acadêmica",
                            "Categoria Administrativa", "Município do Curso", "Sigla da UF"])
       .drop_duplicates("Código do Curso"))
base = base.merge(cad, on="Código do Curso", how="left", validate="one_to_one")

abas, resumo = {}, []
for cod, (nome, curto) in AREAS.items():
    d = base[base["Area_2023"].eq(cod)].reset_index(drop=True)
    pos = int(np.flatnonzero(d["Código da IES"].eq(528))[0])
    tr, _ = train_test_split(np.arange(len(d)), test_size=0.2, random_state=42)
    m = Pipeline([("esc", StandardScaler()), ("km", KMeans(n_clusters=4, random_state=42, n_init=20))]).fit(d.loc[tr, IND])
    g = m.predict(d[IND])
    # letras como na Tabela 3: A = mais públicos; B = melhor org. didático-pedag.; C = mais doutores; D = o restante
    pub = d["Categoria Administrativa"].str.startswith("Pública")
    perfil = pd.DataFrame({"pub": pub.groupby(g).mean(), "org": d["Organizacao_Didatica_2023"].groupby(g).mean(),
                           "dout": d["Doutores_2023"].groupby(g).mean()})
    ordem = [perfil["pub"].idxmax()]
    ordem.append(perfil.drop(index=ordem)["org"].idxmax())
    ordem.append(perfil.drop(index=ordem)["dout"].idxmax())
    ordem.append(perfil.drop(index=ordem).index[0])
    letra = {k: "ABCD"[i] for i, k in enumerate(ordem)}
    d["Grupo"] = [letra[x] for x in g]
    d["Grupo da PUC-Rio"] = np.where(d["Grupo"] == d.loc[pos, "Grupo"], "Sim", "Não")
    d["Curso da PUC-Rio"] = np.where(np.arange(len(d)) == pos, "Sim", "")
    for L in "ABCD":
        s = d[d["Grupo"] == L]
        resumo.append({"Área": nome, "Grupo": L, "Perfil": PERFIS[L], "Grupo da PUC-Rio": "Sim" if L == d.loc[pos, "Grupo"] else "",
                       "Cursos": len(s), "Instituições": s["Código da IES"].nunique(), "% públicos": round(100 * pub[s.index].mean()),
                       "CPC médio": round(s["CPC_2023"].mean(), 2), **{n: round(s[c].mean(), 2) for c, n in zip(IND, NOMES)}})
    t = d[["Grupo", "Curso da PUC-Rio", "Nome da IES", "Sigla da IES", "Organização Acadêmica", "Categoria Administrativa",
           "Município do Curso", "Sigla da UF", "Código da IES", "Código do Curso", "CPC_2023"] + IND].copy()
    t.columns = list(t.columns[:10]) + ["CPC 2023"] + NOMES
    t["_puc"] = t["Curso da PUC-Rio"].eq("Sim")
    abas[curto] = (t.sort_values(["Grupo", "_puc", "CPC 2023"], ascending=[True, False, False]).drop(columns="_puc"),
                   d.loc[pos, "Grupo"])

AZUL, CLARO, AMARELO = "112B5C", "DCE6F2", "FFF2CC"
saida = "resultados_fase3/grupos_C2_3areas.xlsx"
with pd.ExcelWriter(saida, engine="openpyxl") as w:
    r = pd.DataFrame(resumo)
    r.to_excel(w, sheet_name="Resumo dos grupos", index=False, startrow=2)
    ws = w.sheets["Resumo dos grupos"]
    ws["A1"] = "Cenário C2 (8 indicadores do CPC 2023), K-means com K = 4 — perfil médio de cada grupo nas três áreas"
    ws["A2"] = "Modelo ajustado em 80% dos cursos (semente 42) e aplicado a todos. Notas padronizadas de 0 a 5. Em destaque, o grupo da PUC-Rio."
    ws["A1"].font = Font(bold=True, size=12, color=AZUL)
    for i, linha in enumerate(r.itertuples(), start=4):
        if linha[4] == "Sim":
            for c in ws[i]:
                c.fill = PatternFill("solid", fgColor=CLARO); c.font = Font(bold=True)
    for (aba, (t, gp)) in abas.items():
        t.to_excel(w, sheet_name=aba, index=False, startrow=2)
        ws2 = w.sheets[aba]
        ws2["A1"] = f"{AREAS[[k for k, v in AREAS.items() if v[1] == aba][0]][0]} — cursos em cada grupo do C2 (K = 4). A PUC-Rio está no grupo {gp}."
        ws2["A2"] = "Linhas em azul: grupo da PUC-Rio (seus pares). Linha amarela: o curso da PUC-Rio."
        ws2["A1"].font = Font(bold=True, size=12, color=AZUL)
        for i, linha in enumerate(t.itertuples(index=False), start=4):
            cor = AMARELO if linha[1] == "Sim" else (CLARO if linha[0] == gp else None)
            if cor:
                for c in ws2[i]:
                    c.fill = PatternFill("solid", fgColor=cor)
        ws2.freeze_panes = "C4"; ws2.auto_filter.ref = f"A3:{get_column_letter(t.shape[1])}{t.shape[0] + 3}"
    for ws in w.book.worksheets:
        for c in ws[3]:
            c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor=AZUL)
            c.alignment = Alignment(wrap_text=True, vertical="center")
        for j, col in enumerate(ws.iter_cols(min_row=3), start=1):
            larg = max(len(str(c.value)) if c.value is not None else 0 for c in col[:60])
            ws.column_dimensions[get_column_letter(j)].width = min(max(8, larg + 2), 55)
print(pd.DataFrame(resumo)[["Área", "Grupo", "Grupo da PUC-Rio", "Cursos", "Instituições", "% públicos", "CPC médio", "Regime"]].to_string(index=False))
print("ok", saida)
