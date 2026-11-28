from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

RAIZ = Path(".")
BENCH = RAIZ / "saidas_benchmark"
SAIDA = BENCH / "graficos"

COR = {
    "P0": "#2a78d6",
    "P1": "#eb6834",
    "P2": "#1baf7a",
    "P3": "#eda100",
    "Controle": "#6f6e69",
}
NOME_ESTRATEGIA = {
    "P0": "P0 – token",
    "P1": "P1 – senha, pedido direto",
    "P2": "P2 – senha, lista numerada",
    "P3": "P3 – senha, posição pelo código",
}
ESTRATEGIAS = ["P0", "P1", "P2", "P3"]

TEXTO = "#0b0b0b"
TEXTO_2 = "#52514e"
GRADE = "#e4e3df"
AZUL_SEQ = LinearSegmentedColormap.from_list(
    "azul", ["#f3f8fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])

GENEROS = ["Conto", "Crônica", "Fábula", "Lenda", "Relato pessoal", "Artigo de opinião", "Carta aberta", "Editorial", "Redação ENEM", "Resenha crítica"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": GRADE,
    "axes.labelcolor": TEXTO_2,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlecolor": TEXTO,
    "axes.titlelocation": "left",
    "xtick.color": TEXTO_2,
    "ytick.color": TEXTO_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "pdf.fonttype": 42, 
})


def br(v, casas=1, sufixo=""):
    """Número no formato brasileiro (vírgula decimal)."""
    return f"{v:.{casas}f}".replace(".", ",") + sufixo


def eixo_pct(ax, eixo="y"):
    fmt = FuncFormatter(lambda v, _: f"{v:.0f}%")
    (ax.yaxis if eixo == "y" else ax.xaxis).set_major_formatter(fmt)


def grade(ax, eixo="y"):
    ax.grid(axis=eixo, color=GRADE, linewidth=0.8)
    ax.set_axisbelow(True)


def salvar(fig, nome):
    SAIDA.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(SAIDA / f"{nome}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  {nome}.pdf / .png")


def carregar():
    exe = pd.read_json(BENCH / "execucoes.jsonl", lines=True).drop(columns=["texto", "estatisticas", "token"])
    jul = pd.read_json(BENCH / "julgamentos.jsonl", lines=True)
    jul["nota"] = jul[["naturalidade", "aderencia_genero", "coerencia"]].mean(axis=1)
    df = exe.merge(jul[["id", "naturalidade", "aderencia_genero", "coerencia", "nota"]], on="id", how="left")
    df["recuperou"] = df["decodificacao_correta"].astype(float) * 100
    return df


def rotular_barras(ax, barras, valores, fmt, horizontal=False, fontsize=8):
    for b, v in zip(barras, valores):
        if pd.isna(v):
            continue
        if horizontal:
            ax.annotate(fmt(v), (b.get_width(), b.get_y() + b.get_height() / 2),
                        xytext=(3, 0), textcoords="offset points", va="center", ha="left",
                        fontsize=fontsize, color=TEXTO)
        else:
            ax.annotate(fmt(v), (b.get_x() + b.get_width() / 2, b.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                        fontsize=fontsize, color=TEXTO)


# ---------------------------------------------------------------------------
# 5.5 – Estratégias: recuperação e nota (dois painéis, um eixo cada)
# ---------------------------------------------------------------------------
def fig_estrategias(df):
    g = df.groupby("estrategia").agg(rec=("recuperou", "mean"), nota=("nota", "mean")).reindex(ESTRATEGIAS)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6))
    cores = [COR[e] for e in ESTRATEGIAS]

    b = a1.bar(ESTRATEGIAS, g["rec"], color=cores, width=0.62)
    rotular_barras(a1, b, g["rec"], lambda v: br(v, 1, "%"))
    a1.set_ylim(0, 110)
    eixo_pct(a1)
    grade(a1)
    a1.set_title("Mensagens inteiras recuperadas")

    b = a2.bar(ESTRATEGIAS, g["nota"], color=cores, width=0.62)
    rotular_barras(a2, b, g["nota"], lambda v: br(v, 2))
    a2.set_ylim(0, 5)
    a2.set_yticks(range(0, 6))
    grade(a2)
    a2.set_title("Nota média do juiz (1 a 5)")

    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COR[e]) for e in ESTRATEGIAS], labels=[NOME_ESTRATEGIA[e] for e in ESTRATEGIAS], loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    salvar(fig, "5_5a_estrategias_recuperacao_nota")


# ---------------------------------------------------------------------------
# 5.5 – Erro médio de posição de P1 e P2 por modelo (P3 = 0 por construção)
# ---------------------------------------------------------------------------
def fig_erro_posicao(df):
    d = df[df["estrategia"].isin(["P1", "P2"])]
    g = d.groupby(["modelo", "estrategia"])["erro_medio_posicao"].mean().unstack()
    geral = d.groupby("estrategia")["erro_medio_posicao"].mean()
    g = g.sort_values("P1")
    y = np.arange(len(g))
    h = 0.38

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for i, e in enumerate(["P1", "P2"]):
        bar = ax.barh(y + (0.5 - i) * h, g[e], height=h - 0.04, color=COR[e], label=NOME_ESTRATEGIA[e])
        rotular_barras(ax, bar, g[e], lambda v: br(v, 1), horizontal=True)
    ax.set_yticks(y, g.index)
    grade(ax, "x")
    ax.set_title("Distância entre a posição pedida e a posição real da palavra")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlabel("Erro médio de posição (palavras)\n" f"Média geral: P1 {br(geral['P1'])} · P2 {br(geral['P2'])} · P3 0 (posição inserida pelo código)")
    fig.tight_layout()
    salvar(fig, "5_5b_erro_posicao_por_modelo")


# ---------------------------------------------------------------------------
# Mapa de calor genérico
# ---------------------------------------------------------------------------
def heatmap(ax, tabela, fmt, vmin=0, vmax=100, cmap=AZUL_SEQ):
    im = ax.imshow(tabela.values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(tabela.shape[1]), tabela.columns)
    ax.set_yticks(range(tabela.shape[0]), tabela.index)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    # 2px de separação entre as células
    ax.set_xticks(np.arange(-0.5, tabela.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, tabela.shape[0]), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    for i in range(tabela.shape[0]):
        for j in range(tabela.shape[1]):
            v = tabela.values[i, j]
            claro = (v - vmin) / (vmax - vmin) > 0.55
            ax.text(j, i, fmt(v), ha="center", va="center", fontsize=8,
                    color="white" if claro else TEXTO)
    return im


# ---------------------------------------------------------------------------
# 5.6 – Recuperação modelo × estratégia
# ---------------------------------------------------------------------------
def fig_modelo_estrategia(df):
    t = df.pivot_table(index="modelo", columns="estrategia", values="recuperou", aggfunc="mean")[ESTRATEGIAS]
    t = t.sort_values("P0", ascending=False)
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = heatmap(ax, t, lambda v: br(v, 1, "%"))
    ax.xaxis.tick_top()
    ax.set_title("Mensagens inteiras recuperadas, por modelo e estratégia", pad=24)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    fig.tight_layout()
    salvar(fig, "5_6a_recuperacao_modelo_x_estrategia")


# ---------------------------------------------------------------------------
# 5.6 – Compromisso recuperação × nota, P0 e P3, por modelo
# ---------------------------------------------------------------------------
def fig_compromisso(df):
    g = df[df["estrategia"].isin(["P0", "P3"])].groupby(["modelo", "estrategia"]).agg(
        rec=("recuperou", "mean"), nota=("nota", "mean")).unstack()
    fig, ax = plt.subplots(figsize=(7.5, 5))
    # seta do P0 para o P3 de cada modelo
    for m in g.index:
        ax.annotate("", xy=(g.loc[m, ("nota", "P3")], g.loc[m, ("rec", "P3")]),
                    xytext=(g.loc[m, ("nota", "P0")], g.loc[m, ("rec", "P0")]),
                    arrowprops=dict(arrowstyle="-|>", color="#b9b8b3", linewidth=1.2,
                                    shrinkA=5, shrinkB=6, mutation_scale=10), zorder=1)
    for e in ["P0", "P3"]:
        ax.scatter(g[("nota", e)], g[("rec", e)], s=60, color=COR[e], edgecolor="white", linewidth=1.5, zorder=3, label=NOME_ESTRATEGIA[e])
    
    deslocamento = {"qwen3.5:9b": (0, 8), "qwen3:8b": (0, 8), "ministral-3:8b": (6, -11)}
    for m in g.index:
        dx, dy = deslocamento.get(m, (7, -4))
        ax.annotate(m, (g.loc[m, ("nota", "P0")], g.loc[m, ("rec", "P0")]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=8, color=TEXTO_2,
                    ha="center" if dx == 0 else "left")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: br(v, 1)))
    ax.set_xlim(1, 5)
    ax.set_ylim(25, 105)
    eixo_pct(ax)
    ax.set_xlabel("Nota média do juiz (1 a 5)")
    ax.set_ylabel("Mensagens inteiras recuperadas")
    ax.grid(color=GRADE, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Recuperação × qualidade: a seta vai do P0 ao P3 do mesmo modelo")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    salvar(fig, "5_6b_compromisso_recuperacao_x_nota")


# ---------------------------------------------------------------------------
# 5.7 – Recuperação no P0, modelo × gênero
# ---------------------------------------------------------------------------
def fig_modelo_genero(df):
    d = df[df["estrategia"] == "P0"]
    t = d.pivot_table(index="modelo", columns="genero", values="recuperou", aggfunc="mean")
    t = t[[g for g in GENEROS if g in t.columns]]
    t = t.loc[t.mean(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    im = heatmap(ax, t, lambda v: f"{v:.0f}")
    ax.xaxis.tick_top()
    plt.setp(ax.get_xticklabels(), rotation=30, ha="left", rotation_mode="anchor")
    # separa narrativos e dissertativos
    ax.axvline(4.5, color=TEXTO, linewidth=1.2)
    base = t.shape[0] - 0.5
    ax.text(2, base + 0.45, "Narrativo", ha="center", va="top", fontsize=9, color=TEXTO_2)
    ax.text(7, base + 0.45, "Dissertativo", ha="center", va="top", fontsize=9, color=TEXTO_2)
    ax.set_title("P0: mensagens inteiras recuperadas (%), por modelo e gênero")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    fig.tight_layout()
    salvar(fig, "5_7_p0_recuperacao_modelo_x_genero")


# ---------------------------------------------------------------------------
# 5.8 – Tempo por palavra, por modelo e grupo (P0 e P3)
# ---------------------------------------------------------------------------
def fig_tempo(df):
    d = df[df["estrategia"].isin(["P0", "P3"])]
    g = d.groupby(["grupo", "modelo", "estrategia"])["tempo_medio_palavra_s"].mean().unstack()
    g = g.reset_index().sort_values(["grupo", "P0"], ascending=[False, True])
    y = np.arange(len(g))
    h = 0.38
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for i, e in enumerate(["P0", "P3"]):
        bar = ax.barh(y + (0.5 - i) * h, g[e], height=h - 0.04, color=COR[e], label=NOME_ESTRATEGIA[e])
        rotular_barras(ax, bar, g[e], lambda v: br(v, 1, " s"), horizontal=True)
    ax.set_yticks(y, [f"{m}  ({gr})" for gr, m in zip(g["grupo"], g["modelo"])])
    n_b = (g["grupo"] == "B").sum()
    ax.axhline(n_b - 0.5, color=TEXTO_2, linewidth=0.8, linestyle=(0, (3, 3)))
    ax.set_xlabel("Tempo médio por palavra (s)")
    grade(ax, "x")
    ax.set_title("Tempo por palavra secreta – grupo A (sem raciocínio) e B (raciocínio desligado)")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlim(0, g[["P0", "P3"]].values.max() * 1.15)
    fig.tight_layout()
    salvar(fig, "5_8_tempo_por_palavra_grupo")


def main():
    print("Lendo os dados...")
    df = carregar()
    print(f"{len(df)} execuções, {df['nota'].notna().sum()} com nota do juiz.")
    print(f"Gravando em {SAIDA}/")
    fig_estrategias(df)
    fig_erro_posicao(df)
    fig_modelo_estrategia(df)
    fig_compromisso(df)
    fig_modelo_genero(df)
    fig_tempo(df)


if __name__ == "__main__":
    main()
