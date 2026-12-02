"""Static figures for the README. Colours follow one fixed categorical order
(validated for colour-vision deficiency); persistence is a neutral grey reference."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
STYLE = {  # model: (label, colour, linestyle, marker)
    "physics": ("Physics (Makkonen + Macklin)", "#257de0", "-", "o"),
    "gbm": ("ML (gradient boosting)", "#f47230", "-", "s"),
    "gbm_physfeat": ("ML + physics feature", "#00b894", "-", "D"),
    "hybrid": ("Hybrid (physics + ML residual)", "#f2a600", "-", "^"),
    "persistence": ("Persistence (no growth)", "#9c9c9c", "--", None),
}
TIER_TITLE = {"no_lwc": "Met only (no icing sensor)", "lwc": "Met + measured LWC"}


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_horizons(summary: pd.DataFrame, path):
    s = summary[summary["h"] != "rollout"].copy()
    s["h"] = s["h"].astype(int)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, tier in zip(axes, ("no_lwc", "lwc")):
        g = s[s["tier"] == tier]
        for m, (lab, col, ls, mk) in STYLE.items():
            d = g[g["model"] == m].sort_values("h")
            if d.empty:
                continue
            ax.plot(d["h"] / 60, d["rmse_mean"], ls, color=col, lw=2, marker=mk, ms=7,
                    label=lab, markeredgecolor="white", markeredgewidth=1.5)
        ax.set_title(TIER_TITLE[tier], color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("Horizon (h)", color=TEXT2)
        ax.set_xticks([1, 2, 3])
        _style(ax)
    axes[0].set_ylabel("RMSE of ice-thickness change (mm)", color=TEXT2)
    axes[0].set_ylim(bottom=0)
    h, lab = axes[1].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=9,
               labelcolor=TEXT, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Leave-one-event-out error, mean over 8 held-out events", x=0.01,
                 ha="left", color=TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_rollouts(rolls: pd.DataFrame, path, tier="lwc"):
    r = rolls[rolls["tier"] == tier]
    events = sorted(r["event"].unique())
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), sharey=False)
    for ax, ev in zip(axes.flat, events):
        g = r[r["event"] == ev]
        obs = g[g["model"] == "physics"]
        ax.plot(obs["time"], obs["obs"], "o", color=TEXT, ms=5, label="Observed (webcam)")
        for m in ("physics", "gbm", "hybrid"):
            lab, col, ls, mk = STYLE[m]
            d = g[g["model"] == m]
            ax.plot(d["time"], d["pred"], ls, color=col, lw=2, label=lab)
        ax.set_title(f"Event {ev}", color=TEXT, fontsize=10, loc="left")
        ax.tick_params(axis="x", labelrotation=30)
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
        _style(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("Ice thickness (mm)", color=TEXT2)
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=9,
               labelcolor=TEXT, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(f"Held-out events, hourly chained rollout from the first observation: "
                 f"{TIER_TITLE[tier]}", x=0.01, ha="left", color=TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
