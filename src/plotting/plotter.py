from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt

try:
    import mplhep
except ImportError:  # optional style dependency
    mplhep = None


def _to_numpy(x):
    if hasattr(x, "cpu"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


class Plotter:
    """Plotter aligned with ecal-reco-gnn visual style and filenames."""

    def __init__(self, folder: str | Path, overwrite: bool = True, noplot: bool = False, nostyle: bool = False):
        if not nostyle and mplhep is not None:
            mplhep.style.use(mplhep.styles.LHCb2)
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.overwrite = overwrite
        self.noplot = noplot

    def savefig(self, fname: str, closefig: bool = True) -> Path | None:
        if self.noplot:
            return None
        clean = (
            str(fname)
            .replace("\\", "")
            .replace("/", "")
            .replace(" ", "_")
            .replace(":", "_")
            .replace("$", "")
            .replace("^", "")
            .replace("+", "")
            .replace("(", "")
            .replace(")", "")
        )
        out_path = self.folder / clean
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if self.overwrite and out_path.exists():
            out_path.unlink()
        plt.savefig(out_path, dpi=150)
        if closefig:
            plt.close()
        return out_path

    def histplot(self, data, bins=50, limits=None, **kwargs):
        data = _to_numpy(data)
        if mplhep is not None:
            hist = np.histogram(data, bins=bins, range=limits)
            return mplhep.histplot(hist[0], hist[1], histtype="fill", **kwargs)
        return plt.hist(data, bins=bins, range=limits, **kwargs)

    def _plot_single_histogram(self, data, xlabel: str, title: str, filename: str, show_stats: bool = False):
        plt.figure()
        data = _to_numpy(data)
        limits = np.percentile(data, [1, 99]) if len(data) > 0 else None
        label = None
        if show_stats and len(data) > 0:
            label = rf"$\bar{{x}}={np.mean(data):.2g}$, $\sigma={np.std(data):.2g}$"
        self.histplot(data, bins=50, limits=limits, label=label)
        plt.xlabel(xlabel)
        plt.ylabel("Frequency")
        plt.title(title)
        if label:
            plt.legend()
        self.savefig(filename)

    def _plot_scatter(self, x, y, xlabel: str, ylabel: str, title: str, filename: str):
        x = _to_numpy(x)
        y = _to_numpy(y)
        plt.figure()
        axismax = max(np.max(x), np.max(y))
        axismin = min(np.min(x), np.min(y))
        dist = axismax - axismin
        axismax += 0.1 * dist
        axismin -= 0.1 * dist
        plt.scatter(x, y, s=1, alpha=0.5)
        ax = plt.gca()
        ax.set_xlim(axismin, axismax)
        ax.set_ylim(axismin, axismax)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.title(title)
        self.savefig(filename)

    def _plot_density(self, x, y, xlabel: str, ylabel: str, title: str, filename: str):
        x = _to_numpy(x)
        y = _to_numpy(y)
        if len(x) == 0 or len(y) == 0:
            return
        plt.figure()
        try:
            sns.kdeplot(x=x, y=y, fill=True)
        except np.linalg.LinAlgError as error:
            warnings.warn(f"kde failed: {error}")
            return
        ax = plt.gca()
        axismin = min(ax.get_xlim()[0], ax.get_ylim()[0])
        axismax = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.set_xlim(axismin, axismax)
        ax.set_ylim(axismin, axismax)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.title(title)
        self.savefig(filename)

    def plot(self, y_true, y_pred, y_classic=None, stage: str = "train"):
        y_true = _to_numpy(y_true)
        y_pred = _to_numpy(y_pred)
        y_classic = _to_numpy(y_classic) if y_classic is not None else None

        diff_ml = y_pred - y_true
        safe_true = np.where(np.abs(y_true) > 1e-12, y_true, np.nan)
        rel_ml = diff_ml / safe_true

        # Match ecal-reco-gnn file naming convention.
        self._plot_single_histogram(
            diff_ml,
            "Reco - True sig_flux_eTot [GeV]",
            f"Difference {stage}",
            f"Difference_{stage}.png",
            show_stats=True,
        )
        self._plot_single_histogram(
            y_pred,
            "Reco sig_flux_eTot [GeV]",
            f"Predicted {stage}",
            f"Predicted_{stage}.png",
        )
        self._plot_single_histogram(
            y_true,
            "True sig_flux_eTot [GeV]",
            f"True {stage}",
            f"True_{stage}.png",
        )
        self._plot_single_histogram(
            rel_ml[np.isfinite(rel_ml)],
            "(Predicted - True) / True sig_flux_eTot",
            f"RelDifference {stage}",
            f"RelDifference_{stage}.png",
            show_stats=True,
        )

        self._plot_scatter(
            y_true,
            y_pred,
            "True sig_flux_eTot [GeV]",
            "Predicted sig_flux_eTot [GeV]",
            f"Reco vs True sig_flux_eTot {stage}",
            "Predicted_vs_True_scatter.png",
        )
        valid_density = np.isfinite(y_true) & np.isfinite(y_pred)
        self._plot_density(
            y_true[valid_density],
            y_pred[valid_density],
            "True sig_flux_eTot [GeV]",
            "Reco sig_flux_eTot [GeV]",
            f"Reco vs True density sig_flux_eTot {stage}",
            "Predicted_vs_True_density.png",
        )

        if y_classic is None:
            return

        diff_classic = y_classic - y_true
        rel_classic = diff_classic / safe_true

        comp_abs = np.concatenate([diff_classic[np.isfinite(diff_classic)], diff_ml[np.isfinite(diff_ml)]])
        abs_limits = np.percentile(comp_abs, [1, 99]) if len(comp_abs) > 0 else None
        plt.figure()
        self.histplot(
            diff_classic[np.isfinite(diff_classic)],
            bins=50,
            limits=abs_limits,
            alpha=0.5,
            label=f"Classic $\\sigma={np.nanstd(diff_classic):.2g}$",
        )
        self.histplot(
            diff_ml[np.isfinite(diff_ml)],
            bins=50,
            limits=abs_limits,
            alpha=0.5,
            label=f"ML $\\sigma={np.nanstd(diff_ml):.2g}$",
        )
        plt.xlabel("Reco - True sig_flux_eTot [GeV]")
        plt.ylabel("Frequency")
        plt.title(f"ML vs Classical Reco Diff sig_flux_eTot {stage}")
        plt.legend()
        self.savefig(f"ML_vs_Classic_Diff_{stage}.png")

        finite_rel = np.isfinite(rel_classic) & np.isfinite(rel_ml)
        if np.any(finite_rel):
            rel_limits = np.percentile(np.concatenate([rel_classic[finite_rel], rel_ml[finite_rel]]), [1, 99])
            plt.figure()
            self.histplot(
                rel_classic[finite_rel],
                bins=50,
                limits=rel_limits,
                alpha=0.5,
                label=f"Classic $\\sigma={np.nanstd(rel_classic):.2g}$",
            )
            self.histplot(
                rel_ml[finite_rel],
                bins=50,
                limits=rel_limits,
                alpha=0.5,
                label=f"ML $\\sigma={np.nanstd(rel_ml):.2g}$",
            )
            plt.xlabel("(Reco - True) / True sig_flux_eTot")
            plt.ylabel("Frequency")
            plt.title(f"ML vs Classical Reco Rel Diff sig_flux_eTot {stage}")
            plt.legend()
            self.savefig(f"ML_vs_Classic_RelDiff_{stage}.png")

        classic_valid = np.isfinite(y_true) & np.isfinite(y_classic)
        self._plot_scatter(
            y_true[classic_valid],
            y_classic[classic_valid],
            "True sig_flux_eTot [GeV]",
            "Classical sig_flux_eTot [GeV]",
            f"Classical Reco vs True sig_flux_eTot {stage}",
            "Classical_vs_True_scatter.png",
        )
        self._plot_density(
            y_true[classic_valid],
            y_classic[classic_valid],
            "True sig_flux_eTot [GeV]",
            "Reco (classical) sig_flux_eTot [GeV]",
            f"Classical Reco vs True density sig_flux_eTot {stage}",
            "Classical_vs_True_density.png",
        )

    def save_to_root(self, y_true, y_pred, y_classic=None, module_type: int = 4):
        """Save outputs in GNN-compatible ROOT format (outputs.root)."""
        y_true = _to_numpy(y_true).astype(np.float64)
        y_pred = _to_numpy(y_pred).astype(np.float64)
        if y_classic is None:
            y_classic = np.full_like(y_true, np.nan, dtype=np.float64)
        else:
            y_classic = _to_numpy(y_classic).astype(np.float64)

        eps = 1e-8
        diff = y_pred - y_true
        denom = np.where(np.abs(y_true) > eps, y_true, np.nan)
        delta_e_over_e = diff / denom

        out = {
            "sig_flux_eTot": y_true,
            "prediction": y_pred,
            "diff": diff,
            "flux_et": y_classic,
            "deltaEoE": delta_e_over_e,
            "modtype": np.full(y_true.shape[0], int(module_type), dtype=np.int32),
        }

        outputfile = self.folder / "outputs.root"
        try:
            import uproot  # type: ignore

            with uproot.recreate(outputfile) as file:
                file.mktree("clusters_matched", out)
        except Exception as error:
            warnings.warn(f"Failed to write ROOT output {outputfile}: {error}")