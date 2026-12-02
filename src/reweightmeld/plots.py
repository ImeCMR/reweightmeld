"""Figures for reweighting diagnostics and structure analysis. Every function returns a matplotlib Figure.

The package style is applied only while a figure is built (matplotlib's global settings are left alone).
"""
import functools

import numpy as np
import matplotlib.pyplot as plt

from reweightmeld.mbar import kish_ess

BLUE, ORANGE, GREEN, GREY, RED = "#2a78d6", "#eb6834", "#1baf7a", "#7a7a75", "#b8323a"
STYLE = {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
         "grid.color": "#e6e6e3", "axes.axisbelow": True, "legend.frameon": False}


def _styled(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with plt.rc_context(STYLE):
            return fn(*args, **kwargs)
    return wrapper


# ------------------------------------------------------------------------------------------- diagnostics
@_styled
def ladder(stages, alphas, windows, changes):
    """Alphas of every slot over all stages; reweighted window(s) shaded; adaptation stages dotted."""
    R = alphas.shape[1]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for j in range(R):
        ax.plot(stages, alphas[:, j], lw=0.8, color=plt.cm.viridis(j / max(R - 1, 1)))
    for w in windows:
        ax.axvspan(w[0], w[-1], color=BLUE, alpha=0.12)
    for c in changes:
        ax.axvline(c, color=GREY, lw=0.6, ls=":")
    ax.set(xlabel="MELD stage", ylabel="alpha of each slot (0 = target)",
           title=f"Ladder: {len(changes)} stages where alphas changed (dotted); shaded = reweighted window(s)")
    return fig


@_styled
def weight_by_slot(win, target, n_replicas, label=""):
    """Fraction of the target weight carried by each slot, and the overlap between neighbouring slots."""
    fw = np.bincount(win["slot"], weights=win["weight"], minlength=n_replicas)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6))
    a.bar(np.arange(n_replicas), fw, color=BLUE, width=0.8, label="MBAR")
    if "weight_bayes" in win:
        fb = np.bincount(win["slot"], weights=win["weight_bayes"], minlength=n_replicas)
        a.plot(np.arange(n_replicas), fb, "D", ms=4, mfc="white", mec="k", label="BayesMBAR posterior mean")
        a.legend()
    a.set(xlabel=f"replica slot ({target} = target)", ylabel="fraction of the target-state weight",
          title=f"{label}{fw[target]:.0%} of the weight from the target slot itself")
    ov = win["overlap_offdiag"]
    b.plot(np.arange(len(ov)), ov, "o-", color=BLUE, ms=3)
    b.axhline(0.03, color=RED, ls="--", lw=1, label="0.03")
    b.set(xlabel="neighbouring slot pair (k, k+1)", ylabel="MBAR overlap",
          title=f"weakest neighbour overlap {ov.min():.3f} (pair {int(np.argmin(ov))}-{int(np.argmin(ov)) + 1})")
    b.legend()
    return fig


@_styled
def walkers(stages, walker_in_target, g_walker, ess_kish, ess, n_replicas, label=""):
    """Walker in the target slot over time; statistical inefficiency of every walker."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [2, 1]})
    a.scatter(stages, walker_in_target, s=2, c=walker_in_target, cmap="tab20", vmin=0, vmax=max(n_replicas - 1, 1))
    a.set(xlabel="MELD stage", ylabel="walker in the target slot", ylim=(-0.5, n_replicas - 0.5),
          title=f"{label}{len(np.unique(walker_in_target))} of {n_replicas} walkers visited the target slot")
    b.bar(np.arange(len(g_walker)), g_walker, color=GREY, width=0.8)
    b.axhline(np.median(g_walker), color=BLUE, ls="--", lw=1, label=f"median g = {np.median(g_walker):.0f}")
    b.set(xlabel="walker", ylabel="statistical inefficiency g", yscale="log",
          title=f"ESS: Kish {ess_kish:.0f} -> walker-corrected {ess:.1f}")
    b.legend()
    return fig


@_styled
def weight_concentration(weight, stage, ess_corrected, segment=None):
    """How many frames carry the weight; target weight over time.

    segment: window index of every frame (Reweighting.segment). With several windows (--segments), the pooled
    weight per stage steps at window boundaries (each window's mixing fraction is spread over its own stages),
    so the equilibration check is made within each window: the share of its weight in its first half."""
    ws = np.sort(weight)[::-1]
    cw = np.cumsum(ws)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6))
    a.plot(np.arange(1, len(ws) + 1), cw, color=BLUE)
    a.set_xscale("log")
    for q, c in ((0.5, "#86b6ef"), (0.9, "#5598e7"), (0.99, "#256abf"), (0.999, "#104281")):
        n = int(np.searchsorted(cw, q) + 1)
        a.axhline(q, color=c, lw=0.8, ls=":")
        a.plot([n], [q], "o", color=c, ms=5, label=f"{q:.1%} of the weight: {n} frames")
    a.set(xlabel="number of frames (highest weight first)", ylabel="cumulative weight",
          title=f"{len(ws)} frames; Kish ESS {kish_ess(weight):.0f}; walker-corrected ESS {ess_corrected:.1f}")
    a.legend(fontsize=8, loc="lower right")
    segment = np.zeros(len(stage), int) if segment is None else np.asarray(segment)
    wins = np.unique(segment)
    k = max(1, len(np.unique(stage)) // 50)
    first_half = []
    for n, i in enumerate(wins):
        m = segment == i
        us, inv = np.unique(stage[m], return_inverse=True)
        wst = np.bincount(inv, weights=weight[m])
        ki = min(k, len(us))
        b.plot(us, wst, color="#cde2fb", lw=0.6, label="per stage" if n == 0 else None)
        box = np.ones(ki)                                   # running mean without zero padding at the edges
        rm = np.convolve(wst, box, mode="same") / np.convolve(np.ones(len(wst)), box, mode="same")
        b.plot(us, rm, color=BLUE, lw=1.5, label=f"running mean ({k} stages)" if n == 0 else None)
        if n > 0:
            b.axvline(us[0], color=GREY, lw=0.8, ls="--", label="window boundary" if n == 1 else None)
        first_half.append(wst[: len(us) // 2].sum() / wst.sum())
    if len(wins) == 1:
        title = f"first / second half of the window: {first_half[0]:.2f} / {1 - first_half[0]:.2f}"
    else:
        fh = np.array(first_half)
        lo, hi = int(np.argmin(fh)), int(np.argmax(fh))
        title = (f"{len(wins)} windows: first half of each window holds\n"
                 f"{fh[lo]:.2f} (window {wins[lo]}) to {fh[hi]:.2f} (window {wins[hi]}) of its weight")
    b.set(xlabel="MELD stage", ylabel="target weight of the stage", title=title)
    b.legend(fontsize=8)
    return fig


@_styled
def bayes_uncertainty(weight, weight_bayes, weight_bayes_std, coverage=0.999, segment=None):
    """Relative BayesMBAR uncertainty of the frames carrying `coverage` of the weight; Bayes vs MBAR weights.

    segment: window index of every frame. Each window has its own BayesMBAR posterior, so with several windows
    the frames fall on one curve per window; they are coloured by window."""
    order = np.argsort(-weight)
    top = order[: int(np.searchsorted(np.cumsum(weight[order]), coverage) + 1)]
    rel = weight_bayes_std[top] / weight[top]
    seg = np.zeros(len(top), int) if segment is None else np.asarray(segment)[top]
    wins = np.unique(seg)
    multi = len(wins) > 1
    colours = [plt.cm.tab10(n % 10) for n in range(len(wins))] if multi else [BLUE]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6))
    for i, c in zip(wins, colours):
        m = seg == i
        lab = f"window {i}" if multi else None
        a.scatter(weight[top][m], rel[m], s=3, color=c, alpha=0.4, label=lab)
        b.scatter(weight[top][m], weight_bayes[top][m], s=3, color=c, alpha=0.4, label=lab)
    a.axhline(1, color="k", ls="--", lw=1, label="std = weight")
    a.set(xscale="log", yscale="log", xlabel="MBAR weight of the frame", ylabel="BayesMBAR std / weight",
          title=f"Frames carrying {coverage:.1%} of the weight ({len(top)} frames)")
    a.legend(fontsize=7, markerscale=3, ncol=2 if multi else 1)
    lim = [weight[top].min(), weight[top].max()]
    b.plot(lim, lim, color="k", ls="--", lw=1, label="y = x")
    b.set(xscale="log", yscale="log", xlabel="MBAR weight", ylabel="BayesMBAR posterior-mean weight",
          title=f"weight-averaged relative std {np.average(rel, weights=weight[top]):.2f}")
    b.legend(fontsize=7, markerscale=3, ncol=2 if multi else 1)
    return fig


# ------------------------------------------------------------------------------------------- structures
@_styled
def pca_states(P, centres, explained, colours=None):
    """2D density of every set on the reference PCA (first two PCs), with the state centres."""
    allp = np.vstack([p[:, :2] for p in P.values()])
    lo, hi = np.percentile(allp, 0.5, axis=0), np.percentile(allp, 99.5, axis=0)
    pad = 0.08 * (hi - lo)
    rngs = [[lo[0] - pad[0], hi[0] + pad[0]], [lo[1] - pad[1], hi[1] + pad[1]]]
    fig, axs = plt.subplots(1, len(P), figsize=(4.3 * len(P), 4.2), sharex=True, sharey=True, squeeze=False)
    for ax, (k, p) in zip(axs[0], P.items()):
        ax.hist2d(p[:, 0], p[:, 1], bins=60, range=rngs, cmap="Blues", cmin=1)
        ax.plot(centres[:, 0], centres[:, 1], "x", color="k", ms=8, mew=2)
        for j, c in enumerate(centres):
            ax.annotate(f"S{j}", c[:2], xytext=(4, 4), textcoords="offset points", fontsize=8)
        ax.set(title=k, xlabel="PC1 (Å)")
    axs[0, 0].set_ylabel("PC2 (Å)")
    fig.suptitle(f"Cα-distance PCA fitted on the reweighted ensemble (PC1+PC2 = {explained[:2].sum():.0%} of the "
                 f"variance); x = state centres", fontsize=10)
    return fig


@_styled
def state_populations(populations, colours, title=""):
    n = len(next(iter(populations.values())))
    fig, ax = plt.subplots(figsize=(7, 3.4))
    w = 0.8 / len(populations)
    for m, (k, pop) in enumerate(populations.items()):
        ax.bar(np.arange(n) + (m - (len(populations) - 1) / 2) * w, pop, w, color=colours.get(k, GREY), label=k)
    ax.set_xticks(range(n))
    ax.set_xticklabels([f"S{j}" for j in range(n)])
    ax.set(ylabel="population", title=title or "State populations")
    ax.legend(fontsize=8)
    return fig


@_styled
def rmsf_rg(rmsf, rg, colours):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={"width_ratios": [2, 1]})
    for k in rmsf:
        a.plot(np.arange(1, len(rmsf[k]) + 1), rmsf[k], color=colours.get(k, GREY), lw=1.2,
               label=f"{k} (mean {rmsf[k].mean():.1f} Å)")
        b.hist(rg[k], bins=40, histtype="step", lw=1.5, color=colours.get(k, GREY), density=True,
               label=f"{np.median(rg[k]):.1f} Å")
    a.set(xlabel="residue", ylabel="Cα RMSF (Å)", title="Residue fluctuations")
    a.legend(fontsize=8)
    b.set(xlabel="radius of gyration (Å)", ylabel="density", title="median Rg")
    b.legend(fontsize=8)
    return fig


@_styled
def contact_maps(M_upper, M_lower, upper_label, lower_label):
    """Left: M_upper drawn above the diagonal, M_lower below it. Right: M_upper − M_lower (symmetric).
    In the report: upper = reweighted ensemble (all slots, drawn by MBAR weight), lower = frames saved in the
    target slot (drawn without weights).

    M_upper / M_lower are upper-triangular (i < j). With origin="lower" the row index grows upward, so a
    matrix entry [row, col] with row > col is drawn ABOVE the diagonal: M_upper goes in transposed (tril)."""
    M = np.tril(M_upper.T, -1) + np.triu(M_lower, 1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6))
    im = a.imshow(M, cmap="Blues", vmin=0, vmax=1, origin="lower")
    a.set(xlabel="residue", ylabel="residue",
          title=f"Cα contact probability (< 8 Å)\nabove diagonal: {upper_label}; below: {lower_label}")
    fig.colorbar(im, ax=a, fraction=0.046, label="contact probability")
    D = np.triu(M_upper - M_lower, 1)
    lim = max(0.05, float(np.abs(D).max()))
    im2 = b.imshow(D + D.T, cmap="RdBu_r", vmin=-lim, vmax=lim, origin="lower")
    b.set(xlabel="residue", ylabel="residue",
          title=f"Difference: {upper_label} minus {lower_label}\n"
                f"red: more often {upper_label}; blue: more often {lower_label}")
    fig.colorbar(im2, ax=b, fraction=0.046, label="difference in contact probability")
    return fig


@_styled
def restraint_satisfaction(sat, kinds, separation, colours, reference):
    """sat: {set: (frames, groups) bool}. One histogram panel per restraint kind (fraction of that kind's groups
    satisfied per structure, every set), then per-group satisfaction in the `reference` set vs sequence
    separation."""
    ukinds = np.unique(kinds)
    fig, axs = plt.subplots(1, len(ukinds) + 1, figsize=(4.3 * (len(ukinds) + 1), 3.9), squeeze=False)
    axs = axs[0]
    for a, kind in zip(axs, ukinds):
        m = kinds == kind
        for k, s in sat.items():
            frac = s[:, m].mean(1)
            a.hist(frac, bins=(np.arange(m.sum() + 2) - 0.5) / m.sum(), histtype="step", lw=1.5,  # 1 bin per count
                   color=colours.get(k, GREY),
                   density=True, label=f"{k}: mean {frac.mean():.2f}")
        hi = max(s[:, m].mean(1).max() for s in sat.values())
        a.set(xlim=(0, min(1.0, hi * 1.15 + 0.02)), xlabel=f"fraction of the {m.sum()} {kind} groups satisfied",
              ylabel="density (structures)", title=f"{kind}: satisfaction per structure")
        a.set_ylim(top=a.get_ylim()[1] * 1.4)                         # headroom: legend above the bars
        a.legend(fontsize=7, loc="upper right")
    b = axs[-1]
    pg = sat[reference].mean(0)
    for kind, c in zip(ukinds, (GREEN, "#8a4fd0", RED, GREY)):     # not the set colours of the other panels
        m = kinds == kind
        b.scatter(separation[m], pg[m], s=8, alpha=0.6, color=c, label=kind)
    title = f"per group: {np.mean(pg < 0.5):.0%} of groups satisfied\nby < half the ensemble"
    b.set(xscale="symlog", xlabel="sequence separation |i − j| (closest line of the group)",
          ylabel=f"fraction of {reference}\nstructures satisfying", title=title)
    b.legend(fontsize=7)
    return fig
