"""Gráficos do C8 (base 2023 completa) a partir de resultados_c8_base2023/."""
from pathlib import Path
import sys
sys.stdout.reconfigure(encoding="utf-8")   # acentos e sinais no console do Windows
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("resultados_c8_base2023")
AZUL, AZUL_ESC, LARANJA, VERDE = "#2a78d6", "#002060", "#eb6834", "#1baf7a"
TXT, GRADE = "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRADE, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRADE,
                     "xtick.color": TXT, "ytick.color": TXT, "axes.labelcolor": TXT, "legend.frameon": False,
                     "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlecolor": AZUL_ESC})
ler = lambda n: pd.read_csv(R / n, sep=";", decimal=",", encoding="utf-8-sig")
esc = ler("k_escolhido_c8.csv")
perf = ler("perfil_puc_pares_filtros_c8b.csv")

BASES = {"C2_3ciclos": ("C2 · base 3 ciclos", AZUL, "o"),
         "C8a_2023": ("C8a · 2023 completo", LARANJA, "s"),
         "C8b_2023_10": ("C8b · 2023, treino ≥10 participantes", VERDE, "D")}
ordem = ["Engenharia Civil", "Arquitetura e Urbanismo", "Engenharia de Produção", "Engenharia Mecânica",
         "Engenharia Elétrica", "Engenharia Química", "Engenharia Ambiental", "Engenharia de Controle e Automação"]
curto = {a: a.replace("Engenharia de Controle e Automação", "Controle e Automação").replace("Engenharia ", "Eng. ")
         for a in ordem}

# G1 — comparação das bases: silhueta no teste, ganho e ARI no K escolhido
fig, eixos = plt.subplots(1, 3, figsize=(16, 6.4), sharey=True)
metr = [("Silhueta_teste", "Silhueta no teste", None, (0, 0.35)),
        ("Ganho", "Ganho sobre dados sem grupos", 0, (-0.04, 0.09)),
        ("ARI_medio", "Estabilidade (ARI)", 0.80, (0.4, 1.0))]
y = np.arange(len(ordem))[::-1]
for ax, (col, tit, ref, lim) in zip(eixos, metr):
    ax.set_xlim(*lim)
    for j, (b, (rot, cor, mk)) in enumerate(BASES.items()):
        t = esc[esc["Base"] == b].set_index("Área").loc[ordem]
        ax.scatter(t[col], y + (1 - j) * 0.22, color=cor, marker=mk, s=70, label=rot, zorder=3,
                   edgecolor="white", linewidth=1)
    if ref is not None:
        ax.axvline(ref, color=TXT, linestyle=":", linewidth=1.2)
    ax.set_title(tit, loc="left")
    ax.set_yticks(y, [curto[a] for a in ordem])
    ax.grid(axis="y", visible=False)
eixos[2].text(0.81, -0.75, "limite 0,80", fontsize=10, color=TXT)
eixos[2].set_ylim(-1, len(ordem) - 0.4)
fig.suptitle("Ampliar a base para todo o CPC 2023 não melhora a qualidade dos grupos (K escolhido, 100% do treino, 10 divisões)",
             x=0.01, ha="left", fontsize=14, fontweight="bold", color=AZUL_ESC)
h, l = eixos[0].get_legend_handles_labels()
plt.tight_layout(rect=(0, 0.06, 1, 1))
fig.legend(h, l, loc="lower center", ncol=3, fontsize=11)
fig.savefig(R / "g1_comparacao_bases.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# G2 — PUC-Rio × pares × pares de universidades comunitárias × área (C8b) nas 3 áreas
IND = ["ENADE", "IDD", "Mestres", "Doutores", "Regime", "Org. didática", "Infraestrutura", "Oportunidades"]
GR = [("PUC-Rio", AZUL_ESC), ("Pares (todos)", "#FFC000"), ("Pares univ. comunitárias", LARANJA), ("Área", "#9B9683")]
fig, eixos = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
for ax, area in zip(eixos, ["Engenharia Civil", "Arquitetura e Urbanismo", "Engenharia de Produção"]):
    t = perf[perf["Área"] == area].set_index("Grupo")
    x = np.arange(len(IND)); w = 0.2
    for i, (g, cor) in enumerate(GR):
        n = int(t.loc[g, "N"])
        rot = g if g == "PUC-Rio" else f"{g} (n={n})"
        b = ax.bar(x + (i - 1.5) * w, t.loc[g, IND].astype(float), w - 0.02, color=cor, label=rot)
        if g == "PUC-Rio":
            ax.bar_label(b, labels=[f"{v:.1f}".replace(".", ",") for v in t.loc[g, IND].astype(float)],
                         fontsize=9, color=TXT, padding=2)
    ax.set_title(area, loc="left")
    ax.set_ylim(0, 5.6); ax.set_ylabel("Nota padronizada (0–5)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=10)
    ax.grid(axis="x", visible=False)
eixos[-1].set_xticks(np.arange(len(IND)), IND)
fig.suptitle("PUC-Rio × pares do grupo (C8b) × pares de universidades comunitárias × área", x=0.01, ha="left",
             fontsize=14, fontweight="bold", color=AZUL_ESC)
plt.tight_layout()
fig.savefig(R / "g2_puc_pares_filtros.png", dpi=200, bbox_inches="tight"); plt.close(fig)
print("ok")
