import os, pickle, platform, sys, json
import numpy as np

import matplotlib.pyplot as plt
plt.rcParams['axes.linewidth'] = 2
plt.rcParams['xtick.major.size'] = 10
plt.rcParams['xtick.major.width'] = 2
plt.rcParams['ytick.major.size'] = 10
plt.rcParams['ytick.major.width'] = 2

plt.rcParams['xtick.labelsize'] = 14
plt.rcParams['ytick.labelsize'] = 14

plt.rcParams['xtick.minor.size'] = 5
plt.rcParams['xtick.minor.width'] = 1
plt.rcParams['ytick.minor.size'] = 5
plt.rcParams['ytick.minor.width'] = 1

from matplotlib.lines import Line2D
import matplotlib.colors as mcolors
from matplotlib.ticker import ScalarFormatter

from auxiliary_functions import ALLOWED_FLUXES

def milky_way_plot(x_points, y_points, red_x_points, red_y_points, x_label=None, y_label=None, ax=None, guarino_style=False):

    extremes=max([max(x_points+y_points), -min(x_points+y_points)])

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 7))
    else:
        fig = ax.figure
    # --- gray dashed lines ---
    ax.vlines(0, -extremes*1.5, extremes*1.5, colors='gray', linestyles='-', linewidth=1., alpha=0.75)
    ax.hlines(0, -extremes*1.5, extremes*1.5, colors='gray', linestyles='-', linewidth=1., alpha=0.75)
    ax.vlines(1, -extremes*1.5, extremes*1.5, colors='gray', linestyles='-', linewidth=1., alpha=0.25)
    ax.hlines(1, -extremes*1.5, extremes*1.5, colors='gray', linestyles='-', linewidth=1., alpha=0.25)
    ax.vlines(-1, -extremes*1.5, extremes*1.5, colors='gray', linestyles='-', linewidth=1., alpha=0.25)
    ax.hlines(-1, -extremes*1.5, extremes*1.5, colors='gray', linestyles='-', linewidth=1., alpha=0.25)
    ax.vlines(10, -extremes*1.5, extremes*1.5, colors='gray', linestyles='-', linewidth=1., alpha=0.25)
    ax.hlines(10, -extremes*1.5, extremes*1.5, colors='gray', linestyles='-', linewidth=1., alpha=0.25)
    ax.vlines(-10, -extremes*1.5, extremes*1.5, colors='gray', linestyles='-', linewidth=1., alpha=0.25)
    ax.hlines(-10, -extremes*1.5, extremes*1.5, colors='gray', linestyles='-', linewidth=1., alpha=0.25)
    ax.vlines(10**2, -extremes*1.5, extremes*1.5, colors='gray', linestyles='-', linewidth=1., alpha=0.25)
    ax.hlines(10**2, -extremes*1.5, extremes*1.5, colors='gray', linestyles='-', linewidth=1., alpha=0.25)
    ax.vlines(-10**2, -extremes*1.5, extremes*1.5, colors='gray', linestyles='-', linewidth=1., alpha=0.25)
    ax.hlines(-10**2, -extremes*1.5, extremes*1.5, colors='gray', linestyles='-', linewidth=1., alpha=0.25)
    # --- orange area dashed lines ---
    if guarino_style:
        orange_line_x=5
    else:
        orange_line_x=2
    ax.vlines(orange_line_x, -extremes*1.5, extremes*1.5, colors='orange', linestyles='-.', linewidth=1.)
    ax.hlines(orange_line_x, -extremes*1.5, extremes*1.5, colors='orange', linestyles='-.', linewidth=1.)
    ax.vlines(-orange_line_x, -extremes*1.5, extremes*1.5, colors='orange', linestyles='-.', linewidth=1.)
    ax.hlines(-orange_line_x, -extremes*1.5, extremes*1.5, colors='orange', linestyles='-.', linewidth=1.)
    ax.fill_between([-orange_line_x, orange_line_x], -orange_line_x, orange_line_x, color='orange', alpha=0.2, zorder=0)
    # --- the plot ---
    ax.scatter(x_points, y_points, alpha=0.5, color="#5e828c", zorder=2, label='same conclusion')
    ax.scatter(red_x_points, red_y_points, color="#af2212", edgecolor='darkred', linewidth=0.5, s=49, zorder=3, label='conflicting conclusion')
    ax.plot([-extremes*1.5, extremes*1.5], [-extremes*1.5, extremes*1.5], '--', linewidth=1.5, color='gray')
    # --- setting the scales and the embellishments ---
    ax.set_xscale('symlog')
    ax.set_yscale('symlog')

    ax.axis('square')
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_ylim(-extremes*1.2, extremes*1.2)
    ax.set_xlim(-extremes*1.2, extremes*1.2)
    if x_label is not None:
        ax.set_xlabel(x_label, fontsize=16)
    if y_label is not None:
        ax.set_ylabel(y_label, fontsize=16)
    
    return fig, ax

def jane_s_addiction_plot(
    ratios,
    highlight=None,
    order=None,
    linthresh=10.0,
    jitter=0.08,
    seed=0,
    base_color="#5e828c",
    highlight_color="#af2212",
    figsize=(7, 6),
    xlim=None,
    yticks=None,
    ytickslabels=None,
    xlabel=None,
    ax=None,
):
    """
    ratios     : dict {flow: vettore mu_b/mu_a}
    highlight  : dict opzionale {flow: vettore mu_b/mu_a} disegnato in rosso, sopra
    order      : lista di flussi dall'alto verso il basso (default: ordine del dict)
    linthresh  : soglia della regione lineare della symlog (in %)
    jitter     : semiampiezza del jitter verticale (unità di categoria)
    """
    rng = np.random.default_rng(seed)
    highlight = highlight or {}

    if order is None:
        order = list(ratios.keys())
        order += [f for f in highlight if f not in order]
        #order=ALLOWED_FLUXES
       
    # y: primo flusso in alto
        ypos = {f: len(order) - 1 - i for i, f in enumerate(order)}

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    def _scatter(data, color, alpha, size, z):
        for flow, r in data.items():
            if flow not in ypos:
                continue
            #s = 100.0 * (np.asarray(r, dtype=float) - 1.0)
            s = np.asarray(r, dtype=float)
            s = s[np.isfinite(s)]
            y = ypos[flow] + rng.uniform(-jitter, jitter, size=s.size)
            ax.scatter(s, y, s=size, color=color, alpha=alpha,
                       edgecolors="none", zorder=z)

    _scatter(ratios, base_color, 0.6, 18, 3)
    _scatter(highlight, highlight_color, 0.8, 26, 4)

    ax.axvline(0, ls="--", color="#2f3e46", lw=1.2, zorder=2)

    ax.set_xscale("symlog", linthresh=linthresh)
    ax.xaxis.set_major_locator(
        SymmetricalLogLocator(base=10, linthresh=linthresh))
    if xlim is not None:
        ax.set_xlim(*xlim)

    ax.set_yticks(list(ypos.values()))
    if ytickslabels is not None:
        ax.set_yticklabels(ytickslabels)
    else:
        ax.set_yticklabels(list(ypos.keys()))
    ax.set_ylim(-0.6, len(order) - 0.4)

    ax.grid(True, color="0.9", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    ax.set_xlabel(r"expected-value shift  $100\,(\mu_b/\mu_a - 1)$  [%]")
    ax.set_ylabel("flows", fontweight="bold")
    fig.tight_layout()
    return fig, ax


