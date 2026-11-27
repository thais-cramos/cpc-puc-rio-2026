"""Figura do artigo: evolução do CPC contínuo e da nota de regime de trabalho em 2017, 2019 e 2023
nas três áreas aprofundadas (PUC-Rio, pares do grupo de 2023 no C2 e média da área).
Entrada: resultados_notebook_09/evolucao_2017_2023.csv. Saída: diagramas/diagramas_fase3/artigo_fig_evolucao_ciclos.png"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAVY, LARANJA, CINZA, TXT, GRADE = "#112B5C", "#EB6834", "#9AA3B2", "#1F2A44", "#E4E3DF"
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9AA3B2", "xtick.color": TXT, "ytick.color": TXT, "axes.labelcolor": TXT})
AREAS = {5710: "Engenharia Civil", 6208: "Engenharia de Produção", 21: "Arquitetura e Urbanismo"}
LINHAS = [("CPC (contínuo)", "CPC contínuo"), ("Regime de trabalho", "Nota de regime de trabalho")]
SERIES = [("PUC-Rio", NAVY, "o", "PUC-Rio"), ("Pares", LARANJA, "s", "Pares do grupo (C2, 2023)"), ("Área", CINZA, "D", "Média da área")]
ANOS = [2017, 2019, 2023]

e = pd.read_csv("resultados_notebook_09/evolucao_2017_2023.csv", sep=";", decimal=",", encoding="utf-8-sig")
fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex=True)
for j, (cod, nome) in enumerate(AREAS.items()):
    for i, (ind, rot) in enumerate(LINHAS):
        ax = axs[i, j]
        t = e[(e.Area == cod) & (e.Indicador == ind)].set_index("Ano").loc[ANOS]
        for col, cor, mk, _ in SERIES:
            ax.plot(range(3), t[col], color=cor, marker=mk, markersize=4, linewidth=1.6)
        v = t["PUC-Rio"]
        for x, y in zip(range(3), v):
            ax.annotate(f"{y:.2f}".replace(".", ","), (x, y), textcoords="offset points", xytext=(0, 5 if i == 0 else -11),
                        ha="center", fontsize=7.5, color=NAVY)
        ax.set_ylim((2.0, 4.0) if i == 0 else (-0.3, 5.3))
        ax.grid(axis="y", color=GRADE); ax.set_axisbelow(True)
        ax.set_xticks(range(3)); ax.set_xticklabels(ANOS)
        if i == 0:
            ax.set_title(nome, fontsize=10, fontweight="bold", color=NAVY)
        if j == 0:
            ax.set_ylabel(rot, fontsize=9)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], color=c, marker=m, markersize=4, label=l) for _, c, m, l in SERIES],
           loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.04))
fig.tight_layout()
fig.savefig("diagramas/diagramas_fase3/artigo_fig_evolucao_ciclos.png", dpi=300, facecolor="white", bbox_inches="tight")
print("ok")
