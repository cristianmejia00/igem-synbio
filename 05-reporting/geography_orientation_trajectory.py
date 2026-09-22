"""Country paths on the Location Quotient x precedence-orientation plane.

`geography_topic_matrix.py` places each country once on the plane of its overall
Location Quotient (x) and its precedence orientation (y), pooled over all years
(`geography_lead_orientation.png`). This script computes the same two quantities
separately for blocks of years (WINDOWS) and draws each country's path through them.

Per window w and country c:

    log2_lq         = log2( c's share of iGEM teams in w / c's share of papers published in w )
    orientation     = mean delta_q1_years over c's team-topic links whose team year is in w
    pooled          = the same mean over all teams' links in w
    orientation_rel = orientation - pooled

A team-topic link is a team inside the neighbourhood of an overlap topic, using the rule of
`geography_topic_matrix.py`: a circle of RADIUS_MULT x the median distance of the topic's
papers around their median centre; topics with fewer than MIN_NEARBY nearby teams are
skipped. As there, a team counts for its first listed country in the orientation, while the
LQ counts one per team-country (`geography_lq.py`). Each topic keeps its all-years
delta_q1_years from overlap_precedence_full.tsv.

Why two panels: delta_q1_years compares the first-quartile year of a topic's nearby teams
with that of its papers, so the teams' own years enter it, and the pooled orientation can
differ between windows for reasons common to all countries. The left panel shows the raw
values together with the pooled path (all teams: log2 LQ = 0 by definition); the right panel
shows each country relative to the pooled value of its window.

Inputs : joint coords, papers_doc_topics, igem.txt, synbio_openalex.txt,
         overlap_precedence_full.tsv, geography_location_quotient.tsv (colour only)
Outputs: assets/<date>/05/geography_orientation_trajectory.tsv
         assets/<date>/05/geography_orientation_trajectory.png
"""
import sys
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 05-reporting, for setup_run
import geography_lq  # noqa: E402
from geography_topic_matrix import MIN_NEARBY, RADIUS_MULT  # noqa: E402
from setup_run import setup  # noqa: E402

# Today's run folder (assets/<date>/05/); set by setup() when run as a script.
RUN = None

WINDOWS = [(2004, 2009), (2010, 2014), (2015, 2019), (2020, 2025)]
MIN_LINKS = 10     # minimum team-topic links for a country-window point
MIN_POINTS = 2     # minimum points for a country's path to be drawn

RED, BLUE, INK = "#b2182b", "#2166ac", "#1a1a1a"   # overall LQ > 1 / < 1, as in the snapshot


def window_label(w):
    return f"{w[0]}–{str(w[1])[-2:]}"


def country_name(iso3):
    return geography_lq.ISO3_TO_NAME.get(iso3, iso3)


# ── data ──────────────────────────────────────────────────────────────────────
def load_links():
    """One row per (overlap topic, nearby team): the topic's delta_q1 and the team's country and year."""
    dp = (pd.read_csv(RUN.get("05", "joint_umap_papers_xy.tsv"), sep="\t")
          .merge(pd.read_csv(RUN.get("02", "papers_doc_topics.txt"), sep="\t"), on="id"))
    tc = pd.read_csv(RUN.get("05", "joint_umap_teams_xy.tsv"), sep="\t")
    meta = pd.read_csv(RUN.get("00", "igem.txt"), sep="\t", usecols=["UT", "Countries", "Year_y"])
    dt = tc.merge(meta, on="UT")
    dt["country"] = (dt["Countries"].astype(str)
                     .str.replace(",", ";").str.split(";").str[0].str.strip())
    dt = dt[dt["country"].ne("") & dt["country"].ne("nan")].reset_index(drop=True)
    dt["year"] = pd.to_numeric(dt["Year_y"], errors="coerce")

    prec = pd.read_csv(RUN.get("05", "overlap_precedence_full.tsv"), sep="\t")
    dpv = dp[dp["topic"] >= 0]
    tree = cKDTree(dt[["x", "y"]].to_numpy())
    rows = []
    for r in prec.itertuples():
        pts = dpv.loc[dpv["topic"] == r.topic, ["x", "y"]].to_numpy()
        cx, cy = np.median(pts[:, 0]), np.median(pts[:, 1])
        rad = np.median(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)) * RADIUS_MULT
        idx = tree.query_ball_point([cx, cy], rad)
        if len(idx) < MIN_NEARBY:
            continue
        for i in idx:
            rows.append({"topic": int(r.topic), "delta_q1": float(r.delta_q1_years),
                         "UT": dt.at[i, "UT"], "iso3": dt.at[i, "country"], "year": dt.at[i, "year"]})
    return pd.DataFrame(rows)


def lq_by_window(windows):
    """Location Quotient per country and window (counting as in geography_lq.py)."""
    geography_lq.RUN = RUN
    rows = []
    for w in windows:
        igem = geography_lq.count_igem(window=w)
        papers = geography_lq.count_papers(window=w)
        ig_tot, pa_tot = sum(igem.values()), sum(papers.values())
        for iso3, n_team in igem.items():
            n_pap = papers.get(country_name(iso3), 0)
            lq = (n_team / ig_tot) / (n_pap / pa_tot) if n_pap and pa_tot else np.nan
            rows.append({"window": window_label(w), "iso3": iso3, "igem_teams": n_team,
                         "papers": n_pap, "lq": lq,
                         "log2_lq": np.log2(lq) if np.isfinite(lq) and lq > 0 else np.nan})
    return pd.DataFrame(rows)


def orientation_by_window(links, windows):
    """Mean delta_q1 of each country's team-topic links per window, and the pooled mean."""
    out = []
    for w in windows:
        lw = links[links["year"].between(*w)]
        g = (lw.groupby("iso3")
             .agg(n_links=("delta_q1", "size"), n_linked_teams=("UT", "nunique"),
                  orientation=("delta_q1", "mean"),
                  frac_igem_led=("delta_q1", lambda s: (s < 0).mean()))
             .reset_index())
        g["window"] = window_label(w)
        g["pooled"] = lw["delta_q1"].mean()
        g["orientation_rel"] = g["orientation"] - g["pooled"]
        out.append(g)
    return pd.concat(out, ignore_index=True)


# ── figure ────────────────────────────────────────────────────────────────────
def plot_paths(points, pooled, side, path):
    labels = [window_label(w) for w in WINDOWS]
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(17, 7.6), dpi=140, sharex=True)
    panels = [
        (axL, "orientation", "Precedence orientation per window",
         "Precedence orientation  (mean Δq1 of linked topics, years;\nlower = linked to iGEM-led topics)"),
        (axR, "orientation_rel", "Relative to all teams in the same window",
         "Orientation minus all teams' orientation in the window  (years)"),
    ]
    for ax, col, title, ylabel in panels:
        ax.axhline(0, color="0.6", lw=1)
        ax.axvline(0, color="0.6", lw=1)
        for iso3, g in points.groupby("iso3"):
            g = g.set_index("window").reindex([lab for lab in labels if lab in set(g["window"])])
            color = RED if side.get(iso3, 0) > 0 else BLUE
            xs, ys = g["log2_lq"].to_numpy(), g[col].to_numpy()
            for k in range(len(xs) - 1):
                ax.annotate("", xy=(xs[k + 1], ys[k + 1]), xytext=(xs[k], ys[k]),
                            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3, alpha=0.8,
                                            shrinkA=3, shrinkB=3), zorder=3)
            # first point hollow and labelled with its window; later points filled; name at the end
            ax.scatter(xs[:1], ys[:1], s=30, facecolor="white", edgecolor=color, linewidth=1.3, zorder=4)
            ax.scatter(xs[1:], ys[1:], s=22, color=color, edgecolor="white", linewidth=0.5, zorder=4)
            ax.annotate(g.index[0], (xs[0], ys[0]), xytext=(3, -9), textcoords="offset points",
                        fontsize=6, color="0.4")
            ax.annotate(country_name(iso3), (xs[-1], ys[-1]), xytext=(5, 3),
                        textcoords="offset points", fontsize=8, color=color, fontweight="medium")
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("log2 Location Quotient in the window  (right = larger share in iGEM than in the literature)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    # all teams on the raw panel: log2 LQ = 0 by definition, orientation = pooled
    pw = pooled.reindex(labels).dropna()
    axL.plot(np.zeros(len(pw)), pw.to_numpy(), color=INK, ls="--", lw=1.8, marker="o", ms=4, zorder=5)
    for lab, y in pw.items():
        axL.annotate(lab, (0, y), xytext=(-5, 0), textcoords="offset points",
                     ha="right", va="center", fontsize=7, color=INK)
    handles = [
        mlines.Line2D([], [], color=INK, ls="--", marker="o", ms=4, lw=1.8, label="all teams (pooled)"),
        mlines.Line2D([], [], color=RED, marker="o", ms=5, lw=1.3, label="overall LQ > 1"),
        mlines.Line2D([], [], color=BLUE, marker="o", ms=5, lw=1.3, label="overall LQ < 1"),
        mlines.Line2D([], [], color="0.4", marker="o", ms=5, mfc="white", ls="",
                      label="first window (labelled); arrows run forward in time"),
    ]
    axL.legend(handles=handles, fontsize=8, frameon=False, loc="best")
    fig.suptitle(f"Country paths across {', '.join(labels)}  "
                 f"(points with ≥ {MIN_LINKS} team–topic links; paths with ≥ {MIN_POINTS} points)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    print(f"Saved → {path}")


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    links = load_links()
    print(f"team–topic links: {len(links):,}  (teams: {links['UT'].nunique():,})")

    df = (lq_by_window(WINDOWS)
          .merge(orientation_by_window(links, WINDOWS), on=["window", "iso3"], how="outer"))
    bounds = {window_label(w): w for w in WINDOWS}
    df["window_start"] = df["window"].map(lambda lab: bounds[lab][0])
    df["window_end"] = df["window"].map(lambda lab: bounds[lab][1])
    df["country"] = df["iso3"].map(country_name)

    ok = (df["n_links"] >= MIN_LINKS) & np.isfinite(df["log2_lq"])
    n_points = df[ok].groupby("iso3").size()
    df["plotted"] = ok & df["iso3"].isin(n_points[n_points >= MIN_POINTS].index)

    cols = ["iso3", "country", "window", "window_start", "window_end", "igem_teams", "papers",
            "lq", "log2_lq", "n_links", "n_linked_teams", "orientation", "pooled",
            "orientation_rel", "frac_igem_led", "plotted"]
    df = df[cols].sort_values(["iso3", "window_start"]).reset_index(drop=True)
    df.to_csv(RUN.out("geography_orientation_trajectory.tsv"), sep="\t", index=False)

    pooled = df.dropna(subset=["pooled"]).groupby("window")["pooled"].first()
    print("\nPooled orientation (all teams) per window:")
    for lab in [window_label(w) for w in WINDOWS]:
        print(f"  {lab}: {pooled.get(lab, np.nan):+.2f}")

    points = df[df["plotted"]]
    print(f"\nCountries drawn: {points['iso3'].nunique()}  "
          f"(points with ≥ {MIN_LINKS} links, paths with ≥ {MIN_POINTS} points)")
    print(f'  {"country":20s}{"window":>9s}{"log2 LQ":>9s}{"orient":>8s}{"rel":>7s}{"links":>7s}')
    for r in points.itertuples():
        print(f"  {r.country:20s}{r.window:>9s}{r.log2_lq:+9.2f}{r.orientation:+8.2f}"
              f"{r.orientation_rel:+7.2f}{int(r.n_links):7d}")

    lq_all = pd.read_csv(RUN.get("05", "geography_location_quotient.tsv"), sep="\t")
    side = dict(zip(lq_all["iso3"], pd.to_numeric(lq_all["log2_lq_overlap"], errors="coerce")))
    plot_paths(points, pooled, side, RUN.out("geography_orientation_trajectory.png"))
    print(f"Saved → {RUN.out('geography_orientation_trajectory.tsv')}")


if __name__ == "__main__":
    RUN = setup()
    main()
