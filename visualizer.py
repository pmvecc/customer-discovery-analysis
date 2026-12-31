import numpy as np
import seaborn as sns
import matplotlib as mpl

from numpy.polynomial import polynomial

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": "Times New Roman",
        "font.size": 10,
        "axes.titlesize": 12,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.axisbelow": True,
    }
)


def bin_sample_size(n):
    if n == 0:
        return "x"
    if n < 5:
        return "*"
    elif n < 10:
        return "**"
    else:
        return "***"


def generate_heatmap(
    ax,
    hm_color,
    hm_annot,
    annot_fmt="",
    cmap="RdBu_r",
    vmin=-1,
    vmax=1,
):
    hm = sns.heatmap(
        hm_color,
        annot=hm_annot,
        fmt=annot_fmt,
        ax=ax,
        linewidths=0.5,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        annot_kws={"size": 9},
    )

    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=9)


def generate_bar_chart(ax, x, ys):
    bottom = np.zeros(len(x))
    colors = ["black", "red"]
    alphas = [1, 0.5]
    idx = 0
    for label, values in ys.items():
        ax.bar(
            x,
            height=values,
            align="edge",
            label=label,
            width=1,
            bottom=bottom,
            alpha=alphas[idx],
            color=colors[idx],
        )
        bottom += values
        idx += 1
    ax.legend()
    ax.set_ylabel("Number of Observations")
    ax.margins(0)


def generate_dot_plot(ax, x, ys, var_shading=None):
    markers = ["x", "o"]
    x_int = list(range(len(x)))
    idx = 0
    for label, values in ys.items():
        ax.plot(
            x_int,
            values,
            label=label,
            marker=markers[idx],
            color="black",
            linewidth=0,
        )
        if var_shading:
            var_pos = [val + var_shading[label][i] for i, val in enumerate(values)]
            var_neg = [val - var_shading[label][i] for i, val in enumerate(values)]
        else:
            var_pos = [0] * len(x)
            var_neg = [0] * len(x)
        x_extended = [-0.5] + x_int + [len(x) - 0.5]
        ax.fill_between(
            x=x_extended,
            y1=[var_pos[0]] + var_pos + [var_pos[-1]],
            y2=[var_neg[0]] + var_neg + [var_neg[-1]],
            alpha=0.25,
            step="mid",
            color="black",
            linewidth=0,
        )
        ax.margins(0)
        idx += 1
    ax.legend()
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean Posterior Likelihood")