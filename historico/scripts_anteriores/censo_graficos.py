"""Versão anterior (fase 3, antes de knn_referencias.py e rf_regime_esperado.py). Mantida só como registro;
os resultados finais vêm dos scripts de scripts_fase3/. Rodar a partir da raiz do repositório."""
"""Gráficos: composição do regime docente (Censo IES 2023) e resíduo do modelo RF para os cursos da PUC-Rio."""
from pathlib import Path
import sys
sys.stdout.reconfigure(encoding="utf-8")   # acentos e sinais no console do Windows
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("resultados_censo_regime")
AZUL_ESC, AZUL, CINZA, LARANJA = "#002060", "#2a78d6", "#c9c7c1", "#eb6834"
TXT, GRADE = "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRADE, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRADE,
                     "xtick.color": TXT, "ytick.color": TXT, "axes.labelcolor": TXT, "legend.frameon": False,
                     "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlecolor": AZUL_ESC})

ies = pd.read_csv("dados/MICRODADOS_ED_SUP_IES_2023.CSV", sep=";", encoding="latin1", low_memory=False)
bench = pd.read_csv(R / "benchmark_knn_pares_privados.csv", sep=";", decimal=",", encoding="utf-8-sig")
res = pd.read_csv(R / "puc_residuo_modelo_rf.csv", sep=";", decimal=",", encoding="utf-8-sig")

siglas = ["PUC-RIO"] + bench["Sigla"].value_counts().index[:9].tolist()
t = ies[ies["SG_IES"].isin(siglas)].drop_duplicates("SG_IES").set_index("SG_IES").loc[siglas]
n = t["QT_DOC_EXE"]
comp = pd.DataFrame({"Integral": 100 * t["QT_DOC_EX_INT"] / n, "Parcial": 100 * t["QT_DOC_EX_PARC"] / n,
                     "Horista": 100 * t["QT_DOC_EX_HOR"] / n}).sort_values("Horista")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 6.5), gridspec_kw={"width_ratios": [1.15, 1]})
y = np.arange(len(comp))
esq = np.zeros(len(comp))
for col, cor in [("Integral", AZUL_ESC), ("Parcial", AZUL), ("Horista", CINZA)]:
    a1.barh(y, comp[col], left=esq, color=cor, label=col, height=0.66, edgecolor="white", linewidth=2)
    for yi, (l, v) in enumerate(zip(esq, comp[col])):
        if v >= 7:
            a1.text(l + v / 2, yi, f"{v:.0f}%", ha="center", va="center", fontsize=10,
                    color="white" if col != "Horista" else "#0b0b0b")
    esq += comp[col].to_numpy()
rot = [f"{s}  ({int(t.loc[s, 'QT_DOC_EXE'])} doc.)" for s in comp.index]
a1.set_yticks(y, rot)
for lbl in a1.get_yticklabels():
    if lbl.get_text().startswith("PUC-RIO"):
        lbl.set_fontweight("bold"); lbl.set_color(AZUL_ESC)
a1.set_xlim(0, 100); a1.set_xlabel("% dos docentes em exercício (Censo IES 2023)")
a1.set_title("Regime dos docentes: PUC-Rio × IES privadas mais parecidas (kNN)", loc="left")
a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3)
a1.grid(axis="y", visible=False)

r = res.copy()
r["Curso"] = r["Área de Avaliação"].str.title().str.replace("Engenharia ", "Eng. ").str.replace(" E ", " e ").str.replace(" De ", " de ")
r = r.sort_values("Resíduo (real − previsto)")
yy = np.arange(len(r))
a2.hlines(yy, 0, r["Resíduo (real − previsto)"], color=GRADE, linewidth=3)
cores = [LARANJA if v < -10 else AZUL for v in r["Resíduo (real − previsto)"]]
a2.scatter(r["Resíduo (real − previsto)"], yy, color=cores, s=90, zorder=3)
for yi, (v, real) in enumerate(zip(r["Resíduo (real − previsto)"], r["Curso % não horista"])):
    a2.text(v + (2 if v >= 0 else -2), yi, f"{v:+.0f} p.p. (real {real:.0f}%)", va="center",
            ha="left" if v >= 0 else "right", fontsize=10, color=TXT)
a2.axvline(0, color=TXT, linewidth=1)
a2.set_yticks(yy, r["Curso"]); a2.set_xlim(-75, 30)
a2.set_xlabel("% não horistas no curso: real − previsto pelo perfil da IES (p.p.)")
a2.set_title("Cursos da PUC-Rio: real × previsto pela IES", loc="left")
a2.grid(axis="y", visible=False)
plt.tight_layout()
fig.savefig(R / "g_regime_censo_puc.png", dpi=200, bbox_inches="tight"); plt.close(fig)
print("ok")
