"""Matplotlib figures for the Streamlit app."""
from __future__ import annotations

import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

CMAP = "Blues"


def token_strip(tokens: list[str], weights: list[float], per_row: int = 12, title: str | None = None):
    """Words laid out like text, each cell shaded by the <cls> attention weight it received."""
    w = np.asarray(weights, dtype=float)
    n = len(tokens)
    rows = max(1, int(np.ceil(n / per_row)))
    grid = np.full((rows, per_row), np.nan)
    grid.flat[:n] = w
    fig, ax = plt.subplots(figsize=(min(14, 1.05 * per_row + 1), 0.55 * rows + 0.9))
    vmax = float(np.nanmax(grid)) if n else 1.0
    im = ax.imshow(np.ma.masked_invalid(grid), cmap=CMAP, vmin=0, vmax=vmax, aspect="auto")
    for i, tok in enumerate(tokens):
        r, c = divmod(i, per_row)
        ax.text(c, r, textwrap.shorten(tok, 11, placeholder="."), ha="center", va="center", fontsize=8,
                color="white" if w[i] > 0.6 * vmax else "black")
    ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01, label="attention from <cls>")
    if title:
        ax.set_title(title, fontsize=10, loc="left")
    fig.tight_layout()
    return fig


def attention_matrix(labels: list[str], matrix: list[list[float]], max_ticks: int = 60):
    """Full L x L self-attention heatmap (rows = queries, columns = keys)."""
    m = np.asarray(matrix, dtype=float)
    n = m.shape[0]
    size = min(11, 3 + 0.17 * n)
    fig, ax = plt.subplots(figsize=(size, size * 0.9))
    im = ax.imshow(m, cmap=CMAP, vmin=0, vmax=max(m.max(), 1e-9))
    if n <= max_ticks:
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(labels, rotation=90, fontsize=7); ax.set_yticklabels(labels, fontsize=7)
    else:
        ax.set_xlabel("key position"); ax.set_ylabel("query position")
    ax.set_title("Self-attention weights  softmax(QKᵀ/√d_k)  (each row sums to 1)", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    fig.tight_layout()
    return fig


def saturation_curve(dks, scaled, unscaled):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(dks, unscaled, marker="o", label="softmax(q·k)  (no scaling)")
    ax.plot(dks, scaled, marker="o", label="softmax(q·k / √d_k)")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("d_k"); ax.set_ylabel("mean largest weight (10 keys)")
    ax.set_ylim(0, 1.02); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def curves(histories: dict[str, list[dict]]):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    for name, h in histories.items():
        ep = [r["epoch"] for r in h]
        axes[0].plot(ep, [r["train_loss"] for r in h], marker="o", label=name)
        axes[1].plot(ep, [r["val_accuracy"] for r in h], marker="o", label=name)
    axes[0].set_title("training loss", fontsize=10); axes[1].set_title("validation accuracy", fontsize=10)
    for a in axes:
        a.set_xlabel("epoch"); a.grid(alpha=0.3); a.legend(fontsize=8)
    fig.tight_layout()
    return fig


def grouped_bars(groups: list[str], series: dict[str, list[float]], ylabel: str):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    x = np.arange(len(groups)); width = 0.8 / max(1, len(series))
    for i, (name, vals) in enumerate(series.items()):
        bars = ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=name)
        ax.bar_label(bars, fmt="%.3f", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(groups); ax.set_ylabel(ylabel)
    lo = min(min(v) for v in series.values())
    ax.set_ylim(max(0, lo - 0.08), 1.0); ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig
