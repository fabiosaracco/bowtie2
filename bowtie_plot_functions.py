"""Visualisation utilities for the bowtie validate() output."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
from matplotlib.font_manager import FontProperties
from matplotlib.patches import PathPatch
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D


# ── Canonical (x, y) positions for the 7 standard bowtie blocks ──────────────
_CANONICAL_POS = {
    'SCC':         ( 0.0,  0.0),
    'IN':          (-4.5,  0.0),
    'OUT':         ( 4.5,  0.0),
    'TUBES':       ( 0.0, -3.5),
    'INTENDRILS':  (-4.5,  3.5),
    'OUTTENDRILS': ( 4.5,  3.5),
    'OTHERS':      ( 0.0,  4.5),
}

# Short names drawn inside the circles (keys/titles keep the full names)
_BLOCK_SHORT = {'INTENDRILS': 'INTEN/S', 'OUTTENDRILS': 'OUTTEN/S'}

# Default colormaps:
#   blocks → RdYlGn : p=0 (significant) = red, p=1 = green
#   fluxes → RdPu_r : p=0 (significant) = dark purple, p=1 = light
_BLOCK_CMAP = 'cool'
_FLUX_CMAP  = 'cool'

# Two-tailed mode: diverging colormap on the signed score ±(-log10 p)
#   right tail (over-represented)  → red
#   left tail  (under-represented) → blue
#   p ≈ 1                          → white
#_TWO_TAILED_CMAP = 'RdBu_r'
_TWO_TAILED_CMAP = 'coolwarm'
#_TWO_TAILED_CMAP = 'RdYlBu_r'

# Floor for LogNorm (avoids log(0) when a p-value is exactly 0)
_PVAL_FLOOR = 1e-6

_TAIL_SIGN = {'right': 1.0, 'left': -1.0, 'both': 0.0}


def _flux_name(fkey):
    """Normalise a flux key (``'A->B'`` or ``('A', 'B')``) to ``'A->B'``."""
    return '->'.join(fkey) if isinstance(fkey, tuple) else fkey


def _resolve_allowed_fluxes(allowed_fluxes):
    """Return the set of allowed flux names.

    ``None`` → ``ALLOWED_FLUXES`` from auxiliary_functions (the fluxes that
    are possible by construction of the bowtie decomposition).
    """
    if allowed_fluxes is None:
        try:
            from auxiliary_functions import ALLOWED_FLUXES as allowed_fluxes
        except ImportError as exc:
            raise ImportError(
                'allowed_fluxes not given and ALLOWED_FLUXES could not be '
                'imported from auxiliary_functions; pass allowed_fluxes '
                'explicitly.') from exc
    return {_flux_name(k) for k in allowed_fluxes}


def _score(val, two_tailed):
    """Value fed to the colour norm.

    One-tailed: the p-value itself (floored, for LogNorm).
    Two-tailed: sign(tail) * (-log10 p), so that the left tail is negative,
    the right tail positive and p = 1 maps to 0.
    """
    p = max(val['p_value'], _PVAL_FLOOR)
    if not two_tailed:
        return p
    tail = val.get('tail')
    if tail not in _TAIL_SIGN:
        raise ValueError(
            f"two_tailed=True needs a 'tail' entry in 'left'/'right'/'both', "
            f"got {tail!r}")
    return _TAIL_SIGN[tail] * -np.log10(p)


def _signed_norm(log_norm):
    """Symmetric linear norm on ±(-log10 vmin), from a p-value LogNorm."""
    L = -np.log10(log_norm.vmin)
    return mcolors.Normalize(vmin=-L, vmax=L)


def _fdr(p_vals_list, alpha):
    """Benjamini-Hochberg FDR threshold for *p_vals_list* at level *alpha*.

    Returns 0.0 when no hypothesis can be rejected.
    """
    p = np.sort(np.asarray(p_vals_list, dtype=float))
    m = len(p)
    if m == 0:
        return 0.0
    thresholds = np.arange(1, m + 1) * alpha / m
    below = p <= thresholds
    if not np.any(below):
        return 0.0
    return float(thresholds[np.max(np.where(below))])


# ── Helper: layout ────────────────────────────────────────────────────────────

def _positions(blocks):
    """Return {block: (x, y)}, using canonical positions where known."""
    pos, unknown = {}, []
    for b in blocks:
        if b in _CANONICAL_POS:
            pos[b] = _CANONICAL_POS[b]
        else:
            unknown.append(b)
    for i, b in enumerate(unknown):
        angle = 2 * np.pi * i / max(len(unknown), 1)
        pos[b] = (7.0 * np.cos(angle), 7.0 * np.sin(angle))
    return pos


def _radii(block_dict, r_min=0.35, r_max=1.4):
    """Circle radius for each block ∝ log(obs + 1)."""
    names = list(block_dict.keys())
    raw   = np.array([np.log1p(block_dict[b]['obs']) for b in names], dtype=float)
    lo, hi = raw.min(), raw.max()
    s = (raw - lo) / (hi - lo) if hi > lo else np.full(len(raw), 0.5)
    return {b: r_min + s[i] * (r_max - r_min) for i, b in enumerate(names)}


def _linewidths(flux_dict, lw_min=0.8, lw_max=9.0):
    """Arrow linewidth for each flux ∝ log(obs + 1)."""
    if not flux_dict:
        return {}
    keys = list(flux_dict.keys())
    raw  = np.array([np.log1p(flux_dict[k]['obs']) for k in keys], dtype=float)
    lo, hi = raw.min(), raw.max()
    s = (raw - lo) / (hi - lo) if hi > lo else np.full(len(raw), 0.5)
    return {k: lw_min + s[i] * (lw_max - lw_min) for i, k in enumerate(keys)}


def _log_norm(value_dicts, validated_keys=None, fdr_th=None):
    """Build a LogNorm for p-values in *value_dicts*.

    If *validated_keys* is provided, only those entries are used to set vmin.
    If all such p-values are 0 and *fdr_th* > 0, vmin falls back to the
    power of 10 just below *fdr_th*, so the colorbar has a meaningful range.
    The lower bound is always rounded down to the nearest power of 10.
    """
    if validated_keys is not None:
        pvals = [v['p_value']
                 for d in value_dicts
                 for k, v in d.items()
                 if k in validated_keys]
    else:
        pvals = [v['p_value'] for d in value_dicts for v in d.values()]
    pos_pvals = [p for p in pvals if p > 0.0]
    if pos_pvals:
        vmin = 10 ** np.floor(np.log10(min(pos_pvals)))
        vmin = max(_PVAL_FLOOR, vmin)
    elif fdr_th is not None and fdr_th > 0:
        # All validated p-values are 0: anchor range just below the FDR threshold
        vmin = 10 ** np.floor(np.log10(fdr_th))
        vmin = max(_PVAL_FLOOR, vmin)
    else:
        vmin = _PVAL_FLOOR
    return mcolors.LogNorm(vmin=vmin, vmax=1.0)


# ── Helper: drawing primitives ────────────────────────────────────────────────

def _offset_endpoints(x0, y0, x1, y1, r0, r1):
    """Shift arrow start/end to lie on the circle boundaries."""
    dx, dy = x1 - x0, y1 - y0
    d = np.hypot(dx, dy)
    if d < 1e-9:
        return x0, y0, x1, y1
    ux, uy = dx / d, dy / d
    return x0 + r0 * ux, y0 + r0 * uy, x1 - r1 * ux, y1 - r1 * uy


def _draw_self_loop(ax, x, y, r, color, lw, arrow_border=False, dashed=False,
                    border_color='black', border_lw=2.0):
    """Small circular loop drawn above a block circle.

    dashed=True draws a thin dashed loop (flux absent in the data but
    validated as under-represented).
    """
    lr = r * 0.55
    cx, cy = x, y + r + lr
    theta = np.linspace(0.0, 2 * np.pi, 120)
    lx = cx + lr * np.cos(theta)
    ly = cy + lr * np.sin(theta)
    if dashed:
        ax.plot(lx, ly, color=color, lw=1.6, ls=(0, (3, 2)), zorder=2)
        ax.annotate('', xy=(lx[-1], ly[-1] - 0.01), xytext=(lx[-2], ly[-2]),
                    arrowprops=dict(arrowstyle='-|>', color=color, lw=1.6,
                                    mutation_scale=14),
                    zorder=3)
        return
    if arrow_border:
        # The border of a line is a wider line drawn underneath: with a
        # translucent colour it would show through the whole loop. Use the
        # equivalent opaque colour (blended on white) instead.
        r_, g_, b_, a_ = mcolors.to_rgba(color)
        color = (1 - a_ + a_ * r_, 1 - a_ + a_ * g_, 1 - a_ + a_ * b_, 1.0)
    loop_line, = ax.plot(lx, ly, color=color, lw=lw, zorder=2, solid_capstyle='round')
    if arrow_border:
        loop_line.set_path_effects([pe.withStroke(linewidth=lw + border_lw, foreground=border_color)])
    tail_w = max(0.12, lw / 10.0)
    head_w = max(0.40, tail_w * 3.0)
    head_l = max(0.30, head_w * 0.65)
    astyle  = (f'simple,tail_width={tail_w:.3f},'
               f'head_width={head_w:.3f},head_length={head_l:.3f}')
    ann = ax.annotate('', xy=(lx[-1], ly[-1] - 0.01), xytext=(lx[-2], ly[-2]),
                arrowprops=dict(arrowstyle=astyle, color=color, lw=0,
                                mutation_scale=10),
                zorder=3)
    if arrow_border:
        arrow_patch = getattr(ann, 'arrow_patch', None)
        if arrow_patch is not None:
            arrow_patch.set_path_effects(
                [pe.withStroke(linewidth=border_lw, foreground=border_color)])


def _text_patch(ax, s, size, x_c, y_top, bold, color, halo):
    """Draw *s* as a PathPatch of em-size *size* (data units), horizontally
    centred on *x_c*, with the top of its ink box at *y_top*.
    Returns the ink height (data units)."""
    prop = FontProperties(weight='bold' if bold else 'normal')
    tp = TextPath((0, 0), s, size=size, prop=prop)
    ext = tp.get_extents()
    tr = Affine2D().translate(x_c - (ext.x0 + ext.width / 2), y_top - ext.y1)
    patch = PathPatch(tr.transform_path(tp), facecolor=color, lw=0, zorder=5)
    if halo:
        patch.set_path_effects([pe.withStroke(linewidth=2.5, foreground='white')])
    ax.add_patch(patch)
    return ext.height


def _draw_circle_label(ax, x, y, r, label, n_label=None,
                       width_frac=1.6, min_size=0.32, max_size=0.55,
                       n_min_size=0.27):
    """Block name (bold) + optional 'n=...' line, sized to fit the circle and
    centred on it as a group. Sizes are em-sizes in data units, so the text
    scales with the figure like the circles. The name size is the largest that
    fits, clipped to [min_size, max_size] so short names don't balloon and
    small circles stay readable (they may then overflow, on a white halo)."""
    bold = FontProperties(weight='bold')
    ext_l = TextPath((0, 0), label, size=1.0, prop=bold).get_extents()
    h_frac = 0.55 if n_label else 0.75          # share of the diameter for the name
    s_l = min(width_frac * r / ext_l.width, h_frac * 2 * r / ext_l.height / 1.6)
    s_l = float(np.clip(s_l, min_size, max_size))
    h_l = ext_l.height * s_l
    if n_label:
        ext_n = TextPath((0, 0), n_label, size=1.0).get_extents()
        s_n = min(0.8 * s_l, width_frac * r / ext_n.width)
        s_n = max(s_n, n_min_size)
        h_n = ext_n.height * s_n
        gap = 0.25 * h_l
        top = y + (h_l + gap + h_n) / 2
        _text_patch(ax, label, s_l, x, top, True, 'black', True)
        _text_patch(ax, n_label, s_n, x, top - h_l - gap, False, '0.15', True)
    else:
        _text_patch(ax, label, s_l, x, y + h_l / 2, True, 'black', True)


# ── Core scene renderer ───────────────────────────────────────────────────────

def _draw_scene(ax, block_dict, obs_flux_dict, validated_flux_keys,
                radii, lws, pos,
                block_cmap, flux_cmap, block_norm, flux_norm,
                show_block_color, show_block_size,
                show_flux_color, show_flux_size,
                neutral_r=0.55, neutral_lw=2.0,
                neutral_block_color='0.82',
                neutral_arrow_color='black',
                unvalidated_color='0.70',
                unvalidated_flux_alpha=0.20,
                unvalidated_border_alpha=0.5,
                unvalidated_border_lw=1.0,
                validated_block_keys=None,
                arrow_border=False,
                two_tailed=False,
                fit_block_labels=False):
    """Draw one complete bowtie panel onto *ax*.

    Parameters
    ----------
    obs_flux_dict        : dict              – flux entries with obs > 0 only
    validated_flux_keys  : set               – flux keys whose p-value passes FDR threshold
    radii                : dict[str, float]  – circle radius per block
    lws                  : dict[str, float]  – arrow linewidth per flux key
    pos                  : dict[str, tuple]  – (x, y) position per block
    block_cmap           : Colormap          – colormap applied to validated block circles
    flux_cmap            : Colormap          – colormap applied to validated arrows
    block_norm           : Normalize         – norm (log-scale) for block p-values
    flux_norm            : Normalize         – norm (log-scale) for flux p-values
    show_block_color     : bool              – colour validated blocks by their p-value
    show_block_size      : bool              – size blocks by log(obs)
    show_flux_color      : bool              – colour validated arrows by p-value; others gray+behind
    show_flux_size       : bool              – size arrows by log(obs)
    neutral_r            : float             – uniform radius used when show_block_size=False
    neutral_lw           : float             – uniform linewidth used when show_flux_size=False
    neutral_block_color  : str               – fill colour for non-validated / uncoloured blocks
    neutral_arrow_color  : str               – arrow colour when show_flux_color=False
    unvalidated_color    : str               – arrow colour for non-validated observed fluxes
    unvalidated_flux_alpha : float           – alpha for non-validated observed fluxes
    unvalidated_border_alpha : float         – alpha of the black border of non-validated fluxes
    unvalidated_border_lw : float            – border width of non-validated fluxes (validated: 2.0)
    validated_block_keys : set | None        – block keys to colour; None = colour all
    arrow_border         : bool              – if True, draw a thin black stroke around validated arrows
    two_tailed           : bool              – colour by sign(tail)*(-log10 p) with a diverging
                                               norm (entries need a 'tail' key)
    fit_block_labels     : bool              – block name + n sized to fit the circle (data units)
                                               and centred on it; False = old fixed-size text

    Fluxes with obs == 0 that are in *obs_flux_dict* (only validated ones are
    passed, i.e. significantly under-represented absent fluxes) are drawn as
    thin dashed arrows.
    """
    # ── arrows (drawn first, behind circles) ─────────────────────────────────
    for fkey, fval in obs_flux_dict.items():
        if type(fkey) is not tuple:
            src, tgt = fkey.split('->')
        else:
            src, tgt = fkey
        if src not in pos or tgt not in pos:
            continue
        lw = lws.get(fkey, neutral_lw) if show_flux_size else neutral_lw
        if not show_flux_color:
            color = neutral_arrow_color
        elif fkey in validated_flux_keys:
            color = flux_cmap(flux_norm(_score(fval, two_tailed)))
        elif two_tailed:
            # p ≈ 1 is white on the diverging scale: use neutral gray instead
            color = mcolors.to_rgba(unvalidated_color, unvalidated_flux_alpha)
        else:
            rgba = flux_cmap(flux_norm(_score(fval, two_tailed)))
            color = (rgba[0], rgba[1], rgba[2], unvalidated_flux_alpha)
        border = arrow_border
        if show_flux_color and fkey not in validated_flux_keys:
            border_color = (0.0, 0.0, 0.0, unvalidated_border_alpha)
            border_lw = unvalidated_border_lw
        else:
            border_color = 'black'
            border_lw = 2.0
        r0 = radii.get(src, neutral_r) if show_block_size else neutral_r
        r1 = radii.get(tgt, neutral_r) if show_block_size else neutral_r
        absent = fval.get('obs', 0) == 0

        if src == tgt:
            _draw_self_loop(ax, pos[src][0], pos[src][1], r0, color, lw,
                            arrow_border=border, dashed=absent,
                            border_color=border_color, border_lw=border_lw)
        elif absent:
            x0, y0, x1, y1 = _offset_endpoints(
                pos[src][0], pos[src][1], pos[tgt][0], pos[tgt][1], r0, r1)
            ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle='-|>', color=color, lw=1.6,
                                        linestyle=(0, (4, 2)),
                                        mutation_scale=16,
                                        connectionstyle='arc3,rad=0.08'),
                        zorder=2)
        else:
            # Non-validated arrows go behind validated ones
            arrow_zorder = 1 if (show_flux_color and fkey not in validated_flux_keys) else 2
            x0, y0, x1, y1 = _offset_endpoints(
                pos[src][0], pos[src][1], pos[tgt][0], pos[tgt][1], r0, r1)
            tail_w = max(0.12, lw / 10.0)
            head_w = max(0.40, tail_w * 3.0)
            head_l = max(0.30, head_w * 0.65)
            astyle  = (f'simple,tail_width={tail_w:.3f},'
                       f'head_width={head_w:.3f},head_length={head_l:.3f}')
            ann = ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                              arrowprops=dict(
                                  arrowstyle=astyle, color=color, lw=0,
                                  mutation_scale=10,
                                  connectionstyle='arc3,rad=0.08'),
                              zorder=arrow_zorder)
            if border:
                arrow_patch = getattr(ann, 'arrow_patch', None)
                if arrow_patch is not None:
                    arrow_patch.set_path_effects(
                        [pe.withStroke(linewidth=border_lw, foreground=border_color)])

    # ── block circles (drawn after arrows so they sit on top) ─────────────────
    # Equal circles → one common label size, set by the widest name, so the
    # labels look uniform instead of 'IN' huge and 'OUTTEN/S' tiny.
    common_size = None
    if fit_block_labels and not show_block_size:
        bold = FontProperties(weight='bold')
        widest = max(TextPath((0, 0), _BLOCK_SHORT.get(b, b), size=1.0, prop=bold).get_extents().width
                     for b in block_dict)
        common_size = 1.85 * neutral_r / widest
    for b, bval in block_dict.items():
        x, y  = pos[b]
        r     = radii[b] if show_block_size else neutral_r
        is_validated = (validated_block_keys is None or b in validated_block_keys)
        if show_block_color:
            color = block_cmap(block_norm(_score(bval, two_tailed)))
            block_alpha = 1.0 if is_validated else 0.5
        else:
            color = neutral_block_color
            block_alpha = 1.0
        ax.add_patch(plt.Circle((x, y), r, color=color, alpha=block_alpha, ec='black', lw=0.9, zorder=4))
        if fit_block_labels:
            n_label = f'n={bval["obs"]}' if bval.get('obs', 0) > 0 else None
            if common_size is None:
                _draw_circle_label(ax, x, y, r, _BLOCK_SHORT.get(b, b), n_label)
            else:
                _draw_circle_label(ax, x, y, r, _BLOCK_SHORT.get(b, b), n_label,
                                   min_size=common_size, max_size=common_size)
            continue
        fs = max(6, int(10 * r))
        ax.text(x, y + r * 0.18, _BLOCK_SHORT.get(b, b),
                ha='center', va='center', fontsize=fs, fontweight='bold', zorder=5,
                path_effects=[pe.withStroke(linewidth=2, foreground='white')])
        if bval.get('obs', 0) > 0:
            ax.text(x, y - r * 0.28, f'n={bval["obs"]}',
                    ha='center', va='center', fontsize=max(5, fs - 2),
                    color='0.15', zorder=5)

    # ── axis limits ───────────────────────────────────────────────────────────
    xs, ys = zip(*pos.values())
    pad = 2.5
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(min(ys) - pad, max(ys) + pad)
    ax.set_aspect('equal')
    ax.axis('off')


def _add_colorbar(fig, ax, cmap, norm, label, fdr_th=None, shrink=0.65, pad=0.02, orientation='horizontal'):
    """Attach a colorbar with log-scale ticks and an optional FDR marker."""
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap),
                      ax=ax, shrink=shrink, pad=pad,
                      orientation=orientation, label=label)
    fmt = plt.FuncFormatter(lambda x, _: f'{x:.0e}' if x < 0.01 else f'{x:.2f}')
    if orientation == 'horizontal':
        cb.ax.xaxis.set_major_formatter(fmt)
        if fdr_th is not None and fdr_th > 0:
            cb.ax.axvline(x=fdr_th, color='darkmagenta', linestyle='-', linewidth=1.5)
            cb.ax.text(fdr_th, 1.04, 'FDR effective th', color='darkmagenta',
                       ha='center', va='bottom', fontsize=10,
                       transform=cb.ax.get_xaxis_transform())
    else:
        cb.ax.yaxis.set_major_formatter(fmt)
        if fdr_th is not None and fdr_th > 0:
            cb.ax.axhline(y=fdr_th, color='darkmagenta', linestyle='-', linewidth=1.5)
            cb.ax.text(1.05, fdr_th, 'FDR effective th', color='darkmagenta',
                       ha='left', va='center', fontsize=10,
                       transform=cb.ax.get_yaxis_transform())
    return cb


def _add_colorbar_two_tailed(fig, ax, cmap, norm, label, fdr_th=None,
                             shrink=0.65, pad=0.02, orientation='horizontal'):
    """Diverging colorbar for the signed score ±(-log10 p).

    Ticks are labelled as p-values; the left half is the left tail
    (under-represented), the right half the right tail (over-represented).
    A black line at p = 1 separates the two tails. The label goes on top of
    the bar. *fdr_th* is accepted for signature compatibility but not drawn
    (the FDR threshold goes in the figure caption).
    """
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap),
                      ax=ax, shrink=shrink, pad=pad,
                      orientation=orientation)
    L = int(np.floor(norm.vmax))
    ticks = np.arange(-L, L + 1)
    if len(ticks) > 9:                       # keep the bar readable
        step = int(np.ceil(len(ticks) / 9))
        ticks = np.array([t for t in ticks if t % step == 0])
    labels = ['1' if t == 0 else '0.1' if abs(t) == 1 else f'1e-{abs(t)}'
              for t in ticks]
    cb.set_ticks(ticks)
    cb.set_ticklabels(labels)
    horiz = orientation == 'horizontal'
    # Separator between the two tails, at p = 1 (score 0)
    if horiz:
        cb.ax.axvline(x=0.0, color='black', linestyle='-', linewidth=1.5)
        cb.ax.xaxis.set_label_position('top')
        cb.ax.set_xlabel(label, fontsize=12)
    else:
        cb.ax.axhline(y=0.0, color='black', linestyle='-', linewidth=1.5)
        cb.set_label(label, fontsize=12)
    if horiz:
        cb.ax.text(0.0, -1.9, '← under-represented (left tail)', ha='left',
                   va='top', fontsize=12, transform=cb.ax.transAxes)
        cb.ax.text(1.0, -1.9, 'over-represented (right tail) →', ha='right',
                   va='top', fontsize=12, transform=cb.ax.transAxes)
    return cb


# ── Public API ────────────────────────────────────────────────────────────────

def plot_bowtie_blocks(block_dict, flux_dict=None, alpha=0.05, figsize=(7, 6), ax=None,
                       vmin=None, show_colorbar=True, two_tailed=False):
    """Draw a bowtie diagram coloured by block-level statistical validation.

    Parameters
    ----------
    block_dict : dict
        Keys = block labels (``'SCC'``, ``'IN'``, ``'OUT'``, …).
        Values = ``{'obs': int, 'p_value': float, ...}``.
    flux_dict : dict, optional
        If provided, observed fluxes are drawn as thin black arrows.
    alpha : float
        Nominal FDR level. Only blocks that pass Benjamini-Hochberg FDR
        correction are coloured; the rest are shown in neutral gray.
    figsize : tuple
        ``(width, height)`` in inches. Ignored if *ax* is provided.
    ax : matplotlib.axes.Axes, optional
        If provided, draw into this axes instead of creating a new figure.
    vmin : float, optional
        Minimum value for the colour scale. If ``None`` (default) it is
        computed automatically from the data. The maximum is always 1.
    show_colorbar : bool
        If ``False``, the colorbar is not drawn. Default ``True``.
    two_tailed : bool
        If ``True``, ``p_value`` is taken as a two-tailed p-value and every
        entry must carry ``'tail'`` (``'left'``/``'right'``/``'both'``).
        Blocks are coloured on a diverging scale: red = right tail
        (over-represented), blue = left tail (under-represented).

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    # ── FDR threshold
    p_vals_list = [v['p_value'] for v in block_dict.values()]
    fdr_th = _fdr(p_vals_list, alpha)
    validated_keys = {k for k, v in block_dict.items()
                      if fdr_th > 0 and v['p_value'] <= fdr_th}

    # ── Layout
    blocks = list(block_dict.keys())
    pos    = _positions(blocks)
    rmap   = _radii(block_dict)
    obs_flux = ({k: v for k, v in flux_dict.items() if v['obs'] > 0}
                if flux_dict is not None else {})

    # ── Norm (from validated p-values only; fallback to fdr_th if all are 0)
    bnorm = _log_norm([block_dict], validated_keys=validated_keys, fdr_th=fdr_th)
    if vmin is not None:
        bnorm = mcolors.LogNorm(vmin=vmin, vmax=1.0)
    if two_tailed:
        bnorm = _signed_norm(bnorm)
        bcmap = plt.get_cmap(_TWO_TAILED_CMAP)
    else:
        bcmap = plt.get_cmap(_BLOCK_CMAP)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()
    _draw_scene(ax, block_dict, obs_flux_dict=obs_flux, validated_flux_keys=set(),
                radii=rmap, lws={}, pos=pos,
                block_cmap=bcmap, flux_cmap=bcmap, block_norm=bnorm, flux_norm=bnorm,
                show_block_color=True, show_block_size=True,
                show_flux_color=False, show_flux_size=False,
                neutral_r=0.55, neutral_lw=2.0,
                neutral_block_color='0.82',
                neutral_arrow_color='grey',
                validated_block_keys=validated_keys,
                arrow_border=False,
                two_tailed=two_tailed,
                fit_block_labels=True)
    tails = 'two-tailed' if two_tailed else 'one-tailed'
    ax.set_title(f'Blocks  (size ∝ log n, colour = p-value {tails}, FDR α={alpha})',
                 fontsize=10)
    if show_colorbar:
        add_cb = _add_colorbar_two_tailed if two_tailed else _add_colorbar
        add_cb(fig, ax, bcmap, bnorm, 'p-value (blocks)',
               fdr_th=fdr_th if fdr_th > 0 else None)
    fig.tight_layout()
    return fig


def plot_bowtie_fluxes(flux_dict, alpha=0.05, figsize=(7, 6), ax=None,
                       vmin=None, show_colorbar=True,
                       unvalidated_flux_alpha=0.20,
                       two_tailed=False, allowed_fluxes=None):
    """Draw a bowtie diagram coloured by flux-level statistical validation.

    Parameters
    ----------
    flux_dict : dict
        Keys = ``"src->tgt"`` strings.
        Values = ``{'obs': float, 'p_value': float, ...}``.
    alpha : float
        Nominal FDR level. Only fluxes that pass Benjamini-Hochberg FDR
        correction are coloured and drawn in front; others are gray and behind.
    figsize : tuple
        ``(width, height)`` in inches. Ignored if *ax* is provided.
    ax : matplotlib.axes.Axes, optional
        If provided, draw into this axes instead of creating a new figure.
    vmin : float, optional
        Minimum value for the colour scale. If ``None`` (default) it is
        computed automatically from the data. The maximum is always 1.
    show_colorbar : bool
        If ``False``, the colorbar is not drawn. Default ``True``.
    unvalidated_flux_alpha : float
        Opacity of non-validated fluxes (0 = fully transparent, 1 = opaque).
        Lower values make them easier to distinguish from validated fluxes.
    two_tailed : bool
        If ``True``, ``p_value`` is taken as a two-tailed p-value and every
        tested entry must carry ``'tail'`` (``'left'``/``'right'``/``'both'``).
        Arrows are coloured on a diverging scale: red = right tail
        (over-represented), blue = left tail (under-represented).
    allowed_fluxes : iterable of str, optional
        Fluxes that are possible by construction of the bowtie. The FDR
        correction is computed over exactly these (including those with
        obs = 0); impossible fluxes (e.g. ``OUT->IN``) are never tested nor
        drawn. ``None`` → ``ALLOWED_FLUXES`` from auxiliary_functions.

    Drawn fluxes: all allowed fluxes with obs > 0, plus the allowed fluxes
    with obs = 0 that pass the FDR (absent but significantly expected), shown
    as thin dashed arrows.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    allowed = _resolve_allowed_fluxes(allowed_fluxes)
    tested = {k: v for k, v in flux_dict.items() if _flux_name(k) in allowed}

    # ── FDR threshold (computed over all allowed fluxes, obs = 0 included)
    p_vals_list = [v['p_value'] for v in tested.values()]
    fdr_th = _fdr(p_vals_list, alpha) if p_vals_list else 0.0
    validated_keys = {k for k, v in tested.items()
                      if fdr_th > 0 and v['p_value'] <= fdr_th}
    obs_flux = {k: v for k, v in tested.items()
                if v['obs'] > 0 or k in validated_keys}

    # ── Extract blocks from flux keys; dummy block_dict for positioning only
    all_blocks = set()
    for key in obs_flux:
        if type(key) is tuple:
            src, tgt = key
        else:
            src, tgt = key.split('->')
        all_blocks.update([src, tgt])
    dummy_block_dict = {b: {'obs': 0, 'p_value': 1.0} for b in all_blocks}

    # ── Layout
    neutral_r = 0.85
    pos   = _positions(list(all_blocks))
    lwmap = _linewidths({k: v for k, v in obs_flux.items() if v['obs'] > 0})
    rmap  = {b: neutral_r for b in all_blocks}

    # ── Norm (from validated flux p-values only; fallback to fdr_th if all are 0)
    fnorm = _log_norm([obs_flux], validated_keys=validated_keys, fdr_th=fdr_th)
    if vmin is not None:
        fnorm = mcolors.LogNorm(vmin=vmin, vmax=1.0)
    if two_tailed:
        fnorm = _signed_norm(fnorm)
        fcmap = plt.get_cmap(_TWO_TAILED_CMAP)
    else:
        fcmap = plt.get_cmap(_FLUX_CMAP)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()
    _draw_scene(ax, dummy_block_dict, obs_flux_dict=obs_flux,
                validated_flux_keys=validated_keys,
                radii=rmap, lws=lwmap, pos=pos,
                block_cmap=fcmap, flux_cmap=fcmap, block_norm=fnorm, flux_norm=fnorm,
                show_block_color=False, show_block_size=False,
                show_flux_color=True, show_flux_size=True,
                neutral_r=neutral_r, neutral_lw=2.0,
                neutral_block_color='white',
                unvalidated_flux_alpha=unvalidated_flux_alpha,
                validated_block_keys=None,
                arrow_border=True,
                two_tailed=two_tailed,
                fit_block_labels=True)
    tails = 'two-tailed' if two_tailed else 'one-tailed'
    ax.set_title(f'Fluxes  (width ∝ log flux, {tails}, FDR α={alpha} '
                 f'on {len(tested)} allowed)', fontsize=10)
    if show_colorbar:
        add_cb = _add_colorbar_two_tailed if two_tailed else _add_colorbar
        add_cb(fig, ax, fcmap, fnorm, 'p-value (fluxes)',
               fdr_th=fdr_th if fdr_th > 0 else None)
    fig.tight_layout()
    return fig
