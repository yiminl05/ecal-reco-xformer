from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np


def plot_reco_energy_distribution(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    out_path: str | Path,
    *,
    title: str = "True vs reconstructed energy",
    xlabel: str = "Energy (GeV)",
    bins: int = 60,
    density: bool = True,
    figsize: tuple[float, float] = (9.0, 5.5),
) -> Path:
    """
    Save a figure with:
    - separate histograms for true and reco (each uses its own x scale)
    - scatter: true vs predicted (log–log if scales differ strongly; else linear y=x)
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.shape != yp.shape:
        raise ValueError("y_true and y_pred must have the same length.")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Do NOT use a single shared x-range for true vs pred: if scales differ by orders of
    # magnitude (e.g. target ~1e2 vs broken preds ~1e6), overlaid hist makes true look
    # like a spike at "0" and misleads readers.
    fig = plt.figure(figsize=(figsize[0] + 1.0, figsize[1] + 0.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.0], height_ratios=[1.0, 1.0])
    ax_true = fig.add_subplot(gs[0, 0])
    ax_pred = fig.add_subplot(gs[1, 0])
    ax_scatter = fig.add_subplot(gs[:, 1])

    ax_true.hist(yt, bins=bins, density=density, alpha=0.75, color="C0")
    ax_true.set_xlabel(xlabel)
    ax_true.set_ylabel("Density" if density else "Counts")
    ax_true.set_title("True (sig_flux_eTot)")

    ax_pred.hist(yp, bins=bins, density=density, alpha=0.75, color="C1")
    ax_pred.set_xlabel(xlabel)
    ax_pred.set_ylabel("Density" if density else "Counts")
    ax_pred.set_title("Reco (model)")

    use_log = bool(np.all(yt > 0) and np.all(yp > 0))
    ratio = float(np.max(yp) / np.maximum(np.max(yt), 1e-30))
    if use_log and (ratio > 50.0 or ratio < 1.0 / 50.0):
        ax_scatter.scatter(yt, yp, s=8, alpha=0.55, c="C2", edgecolors="none")
        ax_scatter.set_xscale("log")
        ax_scatter.set_yscale("log")
        lo_s = float(min(yt.min(), yp.min()))
        hi_s = float(max(yt.max(), yp.max()))
        ax_scatter.plot([lo_s, hi_s], [lo_s, hi_s], "k--", lw=1.0, alpha=0.7, label="y = x")
        ax_scatter.set_title("True vs reco (log–log)")
    else:
        lo = float(np.min([yt.min(), yp.min()]))
        hi = float(np.max([yt.max(), yp.max()]))
        if lo == hi:
            lo -= 0.5
            hi += 0.5
        ax_scatter.scatter(yt, yp, s=8, alpha=0.55, c="C2", edgecolors="none")
        ax_scatter.plot([lo, hi], [lo, hi], "k--", lw=1.0, alpha=0.7, label="y = x")
        ax_scatter.set_title("True vs reco")
        ax_scatter.set_aspect("equal", adjustable="box")
    ax_scatter.set_xlabel("True energy")
    ax_scatter.set_ylabel("Reconstructed energy")
    ax_scatter.legend(loc="best", fontsize=9)

    fig.suptitle(title, fontsize=12)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path

def plot_resolution_distribution(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    out_path: str | Path,
    *,
    title: str = "Resolution distribution",
    bins: int = 80,
    clip_range: tuple[float, float] = (-1.0, 1.0),
    eps: float = 1e-8,
    density: bool = True,
    figsize: tuple[float, float] = (8.0, 5.0),
) -> Path:
    """
    Plot resolution distribution:
      resolution = (reco - true) / max(true, eps)
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.shape != yp.shape:
        raise ValueError("y_true and y_pred must have the same length.")

    denom = np.maximum(np.abs(yt), float(eps))
    res = (yp - yt) / denom
    lo, hi = float(clip_range[0]), float(clip_range[1])
    clipped = np.clip(res, lo, hi)

    mean = float(np.mean(res))
    std = float(np.std(res))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=figsize, constrained_layout=True)
    ax.hist(
        clipped,
        bins=bins,
        range=(lo, hi),
        density=density,
        alpha=0.65,
        color="C3",
    )
    ax.axvline(0.0, color="k", ls="--", lw=1.0, alpha=0.8)
    ax.set_xlabel("(reco - true) / true")
    ax.set_ylabel("Density" if density else "Counts")
    ax.set_title(title)
    # Explicitly annotate resolution sigma (std) in the plot for easy 1:1 comparison with GNN plots.
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    text_x = xmin + 0.98 * (xmax - xmin)
    text_y = ymax - 0.10 * (ymax - ymin)
    ax.text(
        text_x,
        text_y,
        f"$\\sigma$ = {std:.4f}",
        fontsize=10,
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.7, edgecolor="none"),
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path

def plot_true_pred_histograms_and_scatter(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    out_dir: str | Path,
    *,
    energy_label: str = "E (GeV)",
    target_name: str = "sig_flux_eTot",
) -> None:
    """Generate a set of plots similar to GNN eval output style:
    
    Creates the following plots in out_dir:
      - True_energy_hist.png
      - Predicted_energy_hist.png
      - Predicted_vs_True_scatter.png
      - Predicted_vs_True_density.png
    
    Args:
        y_true: Ground truth energy values
        y_pred: Predicted energy values
        out_dir: Output directory for saving plots
        energy_label: Label for energy axis (default: "E (GeV)")
        target_name: Name of the target variable (default: "sig_flux_eTot")
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.shape != yp.shape:
        raise ValueError("y_true and y_pred must have the same length.")

    import matplotlib

    matplotlib.use("Agg")
    import mplhep
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Match ecal-reco-gnn default plotting style.
    mplhep.style.use(mplhep.styles.LHCb2)

    # True energy histogram
    fig, ax = plt.subplots(figsize=(6.0, 4.5), constrained_layout=True)
    ax.hist(yt, bins=60, color="C0", alpha=0.75)
    ax.set_xlabel(f"True {target_name} [{energy_label}]")
    ax.set_ylabel("Counts")
    ax.set_title(f"True {target_name} distribution")
    fig.savefig(out_dir / "True_energy_hist.png", dpi=150)
    plt.close(fig)

    # Predicted energy histogram
    fig, ax = plt.subplots(figsize=(6.0, 4.5), constrained_layout=True)
    ax.hist(yp, bins=60, color="C1", alpha=0.75)
    ax.set_xlabel(f"Predicted {target_name} [{energy_label}]")
    ax.set_ylabel("Counts")
    ax.set_title(f"Predicted {target_name} distribution")
    fig.savefig(out_dir / "Predicted_energy_hist.png", dpi=150)
    plt.close(fig)

    # Predicted vs True scatter (same logic as ecal-reco-gnn Plotter.plot_scatter).
    plt.figure()
    plt.title(f"Reco vs True Energy test")
    axismax = max(np.max(yt), np.max(yp))
    axismin = min(np.min(yt), np.min(yp))
    dist = axismax - axismin
    axismax += 0.1 * dist
    axismin -= 0.1 * dist
    plt.scatter(yt, yp, s=1, alpha=0.5)
    ax = plt.gca()
    ax.set_xlim(axismin, axismax)
    ax.set_ylim(axismin, axismax)
    plt.xlabel(f"True Energy [{energy_label}]")
    plt.ylabel(f"Reco Energy [{energy_label}]")
    plt.savefig(out_dir / "Predicted_vs_True_scatter.png", dpi=150)
    plt.close()

    # Predicted vs True density (same logic as ecal-reco-gnn Plotter.plot_density).
    plt.figure()
    sns.kdeplot(x=yt, y=yp, fill=True)
    ax = plt.gca()
    axismin = min(ax.get_xlim()[0], ax.get_ylim()[0])
    axismax = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.set_xlim(axismin, axismax)
    ax.set_ylim(axismin, axismax)
    plt.xlabel(f"True Energy [{energy_label}]")
    plt.ylabel(f"Reco Energy [{energy_label}]")
    plt.title("Reco vs True density Energy test")
    plt.savefig(out_dir / "Predicted_vs_True_density.png", dpi=150)
    plt.close()

def plot_resolution_vs_energy(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    out_path: str | Path,
    *,
    title: str = "",
    energy_bins: np.ndarray | None = None,
    eps: float = 1e-8,
    figsize: tuple[float, float] = (8.0, 6.0),
) -> Path:
    """
    Plot energy resolution (sigma of deltaE/E) vs true energy.
    ROOT-style horizontal bar plot similar to GNN's resolution curve.
    
    Args:
        y_true: True energy values
        y_pred: Predicted energy values
        out_path: Output file path
        title: Plot title (empty by default for ROOT style)
        energy_bins: Energy bins for calculating resolution. If None, uses default bins.
        eps: Small value to avoid division by zero
        figsize: Figure size
    
    Returns:
        Path to saved figure
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.shape != yp.shape:
        raise ValueError("y_true and y_pred must have the same length.")

    # Calculate resolution (deltaE/E)
    denom = np.maximum(np.abs(yt), float(eps))
    resolution = (yp - yt) / denom

    # Default energy bins similar to GNN plot (10-100 GeV)
    if energy_bins is None:
        energy_bins = np.array([10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100])

    # Calculate resolution (std) for each energy bin
    bin_centers = []
    bin_widths = []
    resolutions = []
    resolution_errors = []

    for i in range(len(energy_bins) - 1):
        e_low = energy_bins[i]
        e_high = energy_bins[i + 1]
        mask = (yt >= e_low) & (yt < e_high)
        
        if np.sum(mask) > 0:
            res_in_bin = resolution[mask]
            sigma = float(np.std(res_in_bin))
            # Error on std (approximate)
            n = len(res_in_bin)
            sigma_err = sigma / np.sqrt(2 * n) if n > 1 else 0
            
            bin_centers.append((e_low + e_high) / 2)
            bin_widths.append(e_high - e_low)
            resolutions.append(sigma)
            resolution_errors.append(sigma_err)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    
    # ROOT-style: horizontal bars with error bars
    # Use cyan/teal color like GNN plot
    color = '#20B2AA'  # Light sea green / cyan
    
    # Plot horizontal bars (histogram style)
    for i, (center, width, res, err) in enumerate(zip(bin_centers, bin_widths, resolutions, resolution_errors)):
        # Draw horizontal bar
        ax.hlines(y=res, xmin=center - width/2, xmax=center + width/2, 
                  colors=color, linewidth=1.5)
        # Draw error bar (vertical line at center)
        ax.vlines(x=center, ymin=res - err, ymax=res + err, 
                  colors=color, linewidth=1.5)
        # Draw horizontal caps on error bars
        cap_width = width * 0.1
        ax.hlines(y=res - err, xmin=center - cap_width/2, xmax=center + cap_width/2,
                  colors=color, linewidth=1.5)
        ax.hlines(y=res + err, xmin=center - cap_width/2, xmax=center + cap_width/2,
                  colors=color, linewidth=1.5)
    
    # Add legend entry for Pb
    ax.plot([], [], color=color, linewidth=1.5, label='Pb')
    
    # ROOT-style formatting
    ax.set_xlabel(r"E incoming [GeV]", fontsize=14)
    ax.set_ylabel(r"$\sigma(\Delta E / E)$", fontsize=14)
    if title:
        ax.set_title(title, fontsize=13)
    
    # Set limits
    ax.set_xlim(10, 100)
    ax.set_ylim(0, 0.25)
    
    # ROOT-style ticks (minor ticks inside)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(axis='both', which='major', direction='in', length=6, width=1)
    ax.tick_params(axis='both', which='minor', direction='in', length=3, width=1)
    
    # Legend in upper right corner (ROOT style)
    ax.legend(loc='upper right', frameon=True, fontsize=16, 
              handlelength=1.5, handletextpad=0.5)
    
    # Remove grid for ROOT style
    ax.grid(False)
    
    # Tight layout
    plt.tight_layout()

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path

def plot_resolution_vs_et(
    et_true: Sequence[float] | np.ndarray,
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    out_path: str | Path,
    *,
    title: str = "",
    legend_label: str = "Pb",
    et_bins: np.ndarray | None = None,
    eps: float = 1e-8,
) -> Path:
    """
    Plot sigma((pred-true)/true) as a function of true transverse energy Et.
    This is the "resolution vs energy" style used in GNN Resolution plots.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    et = np.asarray(et_true, dtype=np.float64).ravel()
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if not (et.shape == yt.shape == yp.shape):
        raise ValueError("et_true, y_true, y_pred must have the same length.")

    mask = np.isfinite(et) & np.isfinite(yt) & np.isfinite(yp)
    et = et[mask]
    yt = yt[mask]
    yp = yp[mask]

    # Match GNN C++ default: 5 uniform Et bins in [0.5, 5.0].
    if et_bins is None:
        et_bins = np.linspace(0.5, 5.0, 6, dtype=np.float64)

    denom = np.maximum(np.abs(yt), float(eps))
    rel = (yp - yt) / denom

    x = []
    y = []
    yerr = []
    for i in range(len(et_bins) - 1):
        lo = et_bins[i]
        hi = et_bins[i + 1]
        sel = (et >= lo) & (et < hi) & np.isfinite(rel)
        n = int(np.sum(sel))
        if n < 2:
            continue
        sigma = float(np.std(rel[sel]))
        sigma_err = sigma / np.sqrt(max(2 * n, 1))
        x.append((lo + hi) / 2.0)
        y.append(sigma)
        yerr.append(sigma_err)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.6, 7.2))
    # GNN C++ palette first color: (27, 158, 119)
    gnn_color = "#1b9e77"
    ax.errorbar(
        x,
        y,
        yerr=yerr,
        fmt="o-",
        color=gnn_color,
        markersize=7,
        linewidth=3.0,
        capsize=4,
        markerfacecolor=gnn_color,
        markeredgecolor=gnn_color,
        label=legend_label,
    )

    # Axis labels and ranges aligned with GNN C++ script.
    ax.set_xlabel(r"E$_T$ incoming [GeV]", fontsize=22)
    ax.set_ylabel(r"$\sigma(\Delta E / E)$", fontsize=22)
    if title:
        ax.set_title(title, fontsize=20)
    ax.set_xlim(0.5, 5.0)
    ax.set_ylim(0.0, 0.60)
    ax.set_xticks([0.5, 1.5, 2.5, 3.5, 4.5])
    ax.tick_params(axis="both", labelsize=16)
    ax.legend(loc="upper right", frameon=True, fontsize=16, handlelength=1.5, handletextpad=0.5)
    ax.grid(False)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path

def plot_efficiency_vs_et(
    et_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    out_path: str | Path,
    *,
    title_suffix: str = "",
    legend_label: str = "Transformer Reconstruction",
    et_min: float = 0.5,
    et_max: float = 5.0,
    et_bin_width: float = 0.5,
) -> Path:
    """
    Plot reconstruction efficiency vs true transverse energy (Et).

    Efficiency definition (GNN-like simple criterion):
      efficiency = N(prediction > 0) / N(total)
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    et = np.asarray(et_true, dtype=np.float64).ravel()
    pred = np.asarray(y_pred, dtype=np.float64).ravel()
    if et.shape != pred.shape:
        raise ValueError("et_true and y_pred must have the same length.")

    valid = np.isfinite(et) & np.isfinite(pred)
    et = et[valid]
    pred = pred[valid]

    if et.size == 0:
        raise ValueError("No valid entries for efficiency plot.")

    bin_edges = np.arange(et_min, et_max + et_bin_width + 1e-9, et_bin_width)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    eff = np.full_like(centers, np.nan, dtype=np.float64)
    err = np.full_like(centers, np.nan, dtype=np.float64)

    for i in range(len(centers)):
        in_bin = (et >= bin_edges[i]) & (et < bin_edges[i + 1])
        n = int(np.sum(in_bin))
        if n == 0:
            continue
        k = int(np.sum(pred[in_bin] > 0.0))
        p = k / n
        eff[i] = 100.0 * p
        err[i] = 100.0 * np.sqrt(p * (1.0 - p) / max(n, 1))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Match the visual style used in ecal-reco-gnn efficiency plots.
    plt.style.use("seaborn-v0_8-darkgrid")
    fig, ax = plt.subplots(figsize=(10.24, 7.68))
    ax.errorbar(
        centers,
        eff,
        yerr=err,
        fmt="s-",
        color="#ff7f0e",
        markersize=8,
        linewidth=3.0,
        capsize=4,
        label=legend_label,
    )

    ax.set_xlabel(r"True Transverse Energy $E_T$ [GeV]", fontsize=24)
    ax.set_ylabel("Reconstruction Efficiency [%]", fontsize=24)
    title = "Reconstruction Efficiency vs True Transverse Energy"
    if title_suffix:
        title += f"\n{title_suffix}"
    ax.set_title(title, fontsize=22)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xticks(centers)
    ax.tick_params(axis="both", labelsize=18)
    ax.grid(True, alpha=0.22)
    ax.legend(loc="lower left", fontsize=20)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
