"""Country paths on the Location Quotient x precedence-orientation plane.

`geography_topic_matrix.py` places each country once on the plane of its overall
Location Quotient (x) and its precedence orientation (y), pooled over all years
(`geography_lead_orientation.png`). This script computes the same two quantities
over time and draws each country's path through them, under three window schemes
(SCHEMES below):

  blocks      non-overlapping blocks of years (2004-09, 2010-14, 2015-19, 2020-25):
              each point uses separate data, so movement between points is not
              inflated by shared data, at the cost of only 4 points per country.
  cumulative  windows that all start in 2004 and extend to 2009, 2014, 2019, 2025:
              "where the country stood as of year Y". The last point uses exactly
              the same (2004-2025) window as the snapshot, so it lands on the same
              point as that country in geography_lead_orientation.png (see below).
              Consecutive points share most of their data, so paths are smooth and
              late movement is damped.
  rolling     one point per year (5-year window, centred on that year, stepped
              one year at a time): the smoothest paths, but consecutive points
              share most of their data too.

Per window w and country c:

    log2_lq         = log2( c's share of iGEM teams in w / c's share of papers published in w )
    orientation     = mean delta_q1_years over c's team-topic links whose team year is in w
    pooled          = the same mean over all teams' links in w
    orientation_rel = orientation - pooled

A team-topic link is a team inside the neighbourhood of an overlap topic, using the rule of
`geography_topic_matrix.py`: a circle of RADIUS_MULT x the median distance of the topic's
papers around their median centre; topics with fewer than MIN_NEARBY nearby teams are
skipped. As there, a team counts for its first listed country in the orientation, while the
LQ counts one per team-country, and papers count once per distinct listed country
(`geography_lq.py`'s counting, reproduced here). Each topic keeps its all-years
delta_q1_years from overlap_precedence_full.tsv. All computed values are rounded to 3
decimals, matching `geography_lq.py` / `geography_topic_matrix.py`'s convention, so the
TSVs are readable and a shared point (see below) lands on the same rounded coordinate.

A country is drawn if it has >= MIN_TEAMS iGEM teams overall (imported from
geography_topic_matrix.py) — the same population as geography_lead_orientation.png's
dots — regardless of how few team-topic links back a given window's point; a window with
no data for that country is simply skipped (no point to plot), not filtered out.

Why two figures per scheme: delta_q1_years compares the first-quartile year of a topic's
nearby teams with that of its papers, so the teams' own years enter it, and the pooled
orientation (all teams' mean, printed for each scheme) can differ between windows for
reasons common to all countries. The "raw" figure plots each country's own orientation as
is. The "relative" figure plots each country's orientation minus the pooled value of its
window, so a path there shows movement relative to everyone else rather than the shared
drift.

Shared axes with the snapshot. `geography_lead_orientation.png` and the cumulative scheme's
raw figure plot the same two quantities (log2 LQ, precedence orientation), and the
cumulative scheme's last point is that country's snapshot point — so this script computes
axis limits wide enough for both, and re-renders `geography_lead_orientation.png` (via
`geography_topic_matrix.plot_lead_orientation`) using those limits, so the two PNGs can be
placed side by side with the same visual scale. The blocks and rolling schemes instead use
axes fitted to their own data (each scheme's own range can differ a lot from the snapshot's).
Every "raw" figure — the snapshot, all three combined charts, and every per-country page —
is saved at the same fixed canvas size (no bounding-box crop), so files are pixel-for-pixel
comparable even where their axis ranges differ. Per-country pages (one country's path per
PNG, on its scheme's own axes) are written for all three schemes, since the combined charts
are busy once every >=MIN_TEAMS country is included.

Inputs : joint coords, papers_doc_topics, igem.txt, synbio_openalex.txt,
         overlap_precedence_full.tsv, geography_location_quotient.tsv
Outputs (per scheme; "blocks" keeps the original, un-suffixed names):
         assets/<date>/05/geography_orientation_trajectory[_<scheme>].tsv
         assets/<date>/05/geography_orientation_trajectory[_<scheme>]_raw.png
         assets/<date>/05/geography_orientation_trajectory[_<scheme>]_relative.png
         assets/<date>/05/geography_orientation_trajectory[_<scheme>]_raw_by_country/<iso3>.png
Also: assets/<date>/05/geography_lead_orientation.png (re-rendered with shared axes)
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 05-reporting, for setup_run
import geography_lq  # noqa: E402
import geography_topic_matrix as gtm  # noqa: E402
from geography_topic_matrix import MIN_NEARBY, RADIUS_MULT  # noqa: E402
from setup_run import setup  # noqa: E402

# Today's run folder (assets/<date>/05/); set by setup() when run as a script.
RUN = None

RED, BLUE = "#b2182b", "#2166ac"   # overall LQ > 1 / < 1, as in the snapshot

# Fixed canvas shared by every "raw" figure (geography_lead_orientation.png, each
# scheme's combined raw chart, and every per-country page), so they line up
# pixel-for-pixel even though their axis RANGES differ (identical for cumulative and
# the snapshot; each of the three schemes otherwise fits its own data).
SHARED_FIGSIZE = (9.5, 7.6)
SHARED_DPI = 180


@dataclass
class Scheme:
    key: str                # "" for the legacy/default scheme, else a filename suffix
    description: str        # short phrase for figure titles
    windows: list            # chronological list of (start, end) year tuples

    def label(self, w):
        if self.key == "cumulative":
            return f"≤{w[1]}"
        if self.key == "rolling":
            return str((w[0] + w[1]) // 2)
        return f"{w[0]}–{str(w[1])[-2:]}"   # blocks: "2004–09"

    @property
    def labels(self):
        return [self.label(w) for w in self.windows]

    def suffix(self, kind):
        base = "geography_orientation_trajectory"
        tag = f"_{self.key}" if self.key else ""
        return f"{base}{tag}.tsv" if kind == "tsv" else f"{base}{tag}_{kind}.png"

    @property
    def by_country_dir(self):
        """Folder holding this scheme's per-country raw pages (one PNG per country)."""
        tag = f"_{self.key}" if self.key else ""
        return f"geography_orientation_trajectory{tag}_raw_by_country"


SCHEMES = [
    Scheme("", "non-overlapping blocks of years",
           [(2004, 2009), (2010, 2014), (2015, 2019), (2020, 2025)]),
    Scheme("cumulative", "cumulative windows, each starting in 2004",
           [(2004, 2009), (2004, 2014), (2004, 2019), (2004, 2025)]),
    Scheme("rolling", "rolling 5-year windows, stepped one year at a time",
           [(y - 2, y + 2) for y in range(2006, 2024)]),
]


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


def load_igem_country_years():
    """(year, iso3) rows, one per team-country — the counting `geography_lq.count_igem` does."""
    df = pd.read_csv(RUN.get("00", "igem.txt"), sep="\t", usecols=["Year_y", "Countries"])
    df["year"] = pd.to_numeric(df["Year_y"], errors="coerce")
    iso3 = df["Countries"].astype(str).str.replace(",", ";").str.split(";")
    out = df[["year"]].assign(iso3=iso3).explode("iso3")
    out["iso3"] = out["iso3"].str.strip()
    return out[out["iso3"].ne("") & out["iso3"].ne("nan") & out["year"].notna()].reset_index(drop=True)


def load_paper_country_years():
    """(year, country) rows, one per distinct country listed on a paper — as `geography_lq.count_papers`."""
    df = pd.read_csv(RUN.get("01", "synbio_openalex.txt"), sep="\t", usecols=["publication_year", "countries"])
    df["year"] = pd.to_numeric(df["publication_year"], errors="coerce")
    df["_row"] = df.index
    country = df["countries"].astype(str).str.split(";")
    out = df[["year", "_row"]].assign(country=country).explode("country")
    out["country"] = out["country"].str.strip()
    out = out[out["country"].ne("") & out["country"].ne("nan") & out["year"].notna()]
    return out.drop_duplicates(subset=["_row", "country"])[["year", "country"]].reset_index(drop=True)


def load_eligible_countries():
    """iso3 -> overall log2 LQ (colour) for every country with >= MIN_TEAMS total iGEM teams —
    the exact population `geography_topic_matrix.py` plots in geography_lead_orientation.png."""
    lq_all = pd.read_csv(RUN.get("05", "geography_location_quotient.tsv"), sep="\t")
    lq_all["log2_lq_overlap"] = pd.to_numeric(lq_all["log2_lq_overlap"], errors="coerce")
    lq_all["igem_n"] = pd.to_numeric(lq_all["igem_n"], errors="coerce")
    side = dict(zip(lq_all["iso3"], lq_all["log2_lq_overlap"]))
    eligible = set(lq_all.loc[lq_all["igem_n"] >= gtm.MIN_TEAMS, "iso3"])
    return eligible, side


def lq_by_window(igem_cy, papers_cy, scheme):
    """Location Quotient per country and window (counting as in geography_lq.py)."""
    rows = []
    for w in scheme.windows:
        igem_counts = igem_cy.loc[igem_cy["year"].between(*w), "iso3"].value_counts()
        paper_counts = papers_cy.loc[papers_cy["year"].between(*w), "country"].value_counts()
        ig_tot, pa_tot = igem_counts.sum(), paper_counts.sum()
        for iso3, n_team in igem_counts.items():
            n_pap = paper_counts.get(country_name(iso3), 0)
            lq = (n_team / ig_tot) / (n_pap / pa_tot) if n_pap and pa_tot else np.nan
            log2_lq = np.log2(lq) if np.isfinite(lq) and lq > 0 else np.nan
            rows.append({"window": scheme.label(w), "iso3": iso3, "igem_teams": int(n_team),
                         "papers": int(n_pap),
                         "lq": round(float(lq), 3) if np.isfinite(lq) else np.nan,
                         "log2_lq": round(float(log2_lq), 3) if np.isfinite(log2_lq) else np.nan})
    return pd.DataFrame(rows)


def orientation_by_window(links, scheme):
    """Mean delta_q1 of each country's team-topic links per window, and the pooled mean."""
    out = []
    for w in scheme.windows:
        lw = links[links["year"].between(*w)]
        g = (lw.groupby("iso3")
             .agg(n_links=("delta_q1", "size"), n_linked_teams=("UT", "nunique"),
                  orientation=("delta_q1", "mean"),
                  frac_igem_led=("delta_q1", lambda s: (s < 0).mean()))
             .reset_index())
        g["window"] = scheme.label(w)
        pooled = round(float(lw["delta_q1"].mean()), 3) if len(lw) else np.nan
        g["orientation"] = g["orientation"].round(3)
        g["pooled"] = pooled
        g["orientation_rel"] = (g["orientation"] - g["pooled"]).round(3)
        g["frac_igem_led"] = g["frac_igem_led"].round(3)
        out.append(g)
    return pd.concat(out, ignore_index=True)


# ── figure ────────────────────────────────────────────────────────────────────
def _draw_country_paths(ax, points, col, side, labels):
    """One arrowed path per country (forward in time) on ax, coloured by overall LQ side."""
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


def _finish_axes(ax, ylabel, title, xlim=None, ylim=None):
    ax.axhline(0, color="0.6", lw=1)
    ax.axvline(0, color="0.6", lw=1)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("log2 Location Quotient in the window  (right = larger share in iGEM than in the literature)")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)


def _legend_handles(country_label="first window (labelled); arrows run forward in time"):
    return [
        mlines.Line2D([], [], color=RED, marker="o", ms=5, lw=1.3, label="overall LQ > 1"),
        mlines.Line2D([], [], color=BLUE, marker="o", ms=5, lw=1.3, label="overall LQ < 1"),
        mlines.Line2D([], [], color="0.4", marker="o", ms=5, mfc="white", ls="", label=country_label),
    ]


def _suptitle(scheme):
    return (f"Country paths — {scheme.description}  "
            f"(every country with ≥ {gtm.MIN_TEAMS} iGEM teams overall)")


def compute_shared_limits(xs_list, ys_list, pad_frac=0.08, extra_right=0.6, extra_top=0.35):
    """Axis limits comfortably containing every point in xs_list/ys_list, with a little
    extra room on the right/top for the country-name / window-label text that sits just
    past each point."""
    xs = np.concatenate([np.asarray(a, dtype=float) for a in xs_list])
    ys = np.concatenate([np.asarray(a, dtype=float) for a in ys_list])
    xs, ys = xs[np.isfinite(xs)], ys[np.isfinite(ys)]
    x_lo, x_hi = xs.min(), xs.max()
    y_lo, y_hi = ys.min(), ys.max()
    xr, yr = x_hi - x_lo, y_hi - y_lo
    return ((x_lo - pad_frac * xr, x_hi + pad_frac * xr + extra_right),
            (y_lo - pad_frac * yr, y_hi + pad_frac * yr + extra_top))


def plot_raw(points, side, scheme, path, xlim=None, ylim=None,
            figsize=(9.5, 7.6), dpi=180, tight=True):
    """Each country's own orientation per window (no shared reference line).

    With ``xlim``/``ylim`` given and ``tight=False``, the canvas is saved at exactly
    ``figsize`` x ``dpi`` pixels (no bounding-box crop) — see the module docstring.
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=140)
    _draw_country_paths(ax, points, "orientation", side, scheme.labels)
    _finish_axes(ax, "Precedence orientation  (mean Δq1 of linked topics, years;\nlower = linked to iGEM-led topics)",
                "Precedence orientation per window", xlim=xlim, ylim=ylim)
    ax.legend(handles=_legend_handles(), fontsize=8, frameon=False, loc="best")
    fig.suptitle(_suptitle(scheme), fontsize=11)
    fig.tight_layout()
    if tight:
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
    else:
        fig.savefig(path, dpi=dpi)
    plt.close(fig)
    print(f"Saved → {path}")


def plot_relative(points, side, scheme, path):
    """Each country's orientation minus the pooled (all-teams) orientation of its window."""
    fig, ax = plt.subplots(figsize=(9.5, 7.6), dpi=140)
    _draw_country_paths(ax, points, "orientation_rel", side, scheme.labels)
    _finish_axes(ax, "Orientation minus all teams' orientation in the window  (years)",
                "Precedence orientation relative to all teams in the same window")
    ax.legend(handles=_legend_handles(), fontsize=8, frameon=False, loc="best")
    fig.suptitle(_suptitle(scheme), fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {path}")


def plot_raw_one_country(iso3, points, side, scheme, xlim, ylim, path,
                         figsize=SHARED_FIGSIZE, dpi=SHARED_DPI):
    """The raw figure for a single country, on the given axes/canvas — used because the
    combined chart (every >= MIN_TEAMS country) is too busy to read one country in it.
    ``xlim``/``ylim`` are the scheme's own axes (shared with the snapshot for the
    cumulative scheme, fitted to its own data for blocks/rolling — see main())."""
    sub = points[points["iso3"] == iso3]
    fig, ax = plt.subplots(figsize=figsize, dpi=140)
    _draw_country_paths(ax, sub, "orientation", side, scheme.labels)
    _finish_axes(ax, "Precedence orientation  (mean Δq1 of linked topics, years;\nlower = linked to iGEM-led topics)",
                f"{country_name(iso3)} — {scheme.description}", xlim=xlim, ylim=ylim)
    ax.legend(handles=_legend_handles(country_label="first window (labelled)"),
              fontsize=8, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)   # no bbox_inches: fixed canvas, matches the shared figures
    plt.close(fig)


# ── per-scheme table ────────────────────────────────────────────────────────────
def build_scheme_table(scheme, links, igem_cy, papers_cy, eligible):
    """LQ + orientation per country and window; ``plotted`` marks eligible countries'
    windows that have both values (i.e. skips only windows with no data for that country)."""
    df = lq_by_window(igem_cy, papers_cy, scheme).merge(
        orientation_by_window(links, scheme), on=["window", "iso3"], how="outer")
    bounds = {scheme.label(w): w for w in scheme.windows}
    df["window_start"] = df["window"].map(lambda lab: bounds[lab][0])
    df["window_end"] = df["window"].map(lambda lab: bounds[lab][1])
    df["country"] = df["iso3"].map(country_name)

    has_point = np.isfinite(df["log2_lq"]) & np.isfinite(df["orientation"])
    df["plotted"] = has_point & df["iso3"].isin(eligible)

    cols = ["iso3", "country", "window", "window_start", "window_end", "igem_teams", "papers",
            "lq", "log2_lq", "n_links", "n_linked_teams", "orientation", "pooled",
            "orientation_rel", "frac_igem_led", "plotted"]
    return df[cols].sort_values(["iso3", "window_start"]).reset_index(drop=True)


def report_scheme(scheme, df):
    print(f"\n{'=' * 70}\n{scheme.key or 'blocks'} — {scheme.description}\n{'=' * 70}")
    tsv_path = RUN.out(scheme.suffix("tsv"))
    df.to_csv(tsv_path, sep="\t", index=False)

    pooled = df.dropna(subset=["pooled"]).groupby("window")["pooled"].first()
    print("Pooled orientation (all teams) per window:")
    for lab in scheme.labels:
        print(f"  {lab}: {pooled.get(lab, np.nan):+.2f}")

    points = df[df["plotted"]]
    print(f"\nCountries drawn: {points['iso3'].nunique()}  "
          f"(>= {gtm.MIN_TEAMS} iGEM teams overall, same population as geography_lead_orientation.png)")
    print(f'  {"country":20s}{"window":>9s}{"log2 LQ":>9s}{"orient":>8s}{"rel":>7s}{"links":>7s}')
    for r in points.itertuples():
        print(f"  {r.country:20s}{r.window:>9s}{r.log2_lq:+9.2f}{r.orientation:+8.2f}"
              f"{r.orientation_rel:+7.2f}{int(r.n_links):7d}")
    print(f"Saved → {tsv_path}")


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    links = load_links()
    print(f"team–topic links: {len(links):,}  (teams: {links['UT'].nunique():,})")

    igem_cy = load_igem_country_years()
    papers_cy = load_paper_country_years()
    eligible, side = load_eligible_countries()
    print(f"Eligible countries (>= {gtm.MIN_TEAMS} iGEM teams overall): {len(eligible)}")

    tables = {}
    for scheme in SCHEMES:
        df = build_scheme_table(scheme, links, igem_cy, papers_cy, eligible)
        report_scheme(scheme, df)
        tables[scheme.key or "blocks"] = df

    # every scheme's relative figure: own auto-scale, unchanged.
    for scheme in SCHEMES:
        key = scheme.key or "blocks"
        points = tables[key][tables[key]["plotted"]]
        plot_relative(points, side, scheme, RUN.out(scheme.suffix("relative")))

    # Axes for the cumulative scheme's raw figure are shared with the snapshot
    # (geography_lead_orientation.png), since the cumulative scheme's last point
    # (window ≤2025) is that country's snapshot point exactly; blocks and rolling
    # each get axes fitted to their own data instead. All three raw figures — and
    # every per-country page — share one fixed canvas size (SHARED_FIGSIZE/DPI).
    gtm.RUN = RUN
    disp = gtm.compute_matrix()["disp"]
    cum_points = tables["cumulative"][tables["cumulative"]["plotted"]]
    shared_xlim, shared_ylim = compute_shared_limits(
        [disp["log2_lq_overlap"].to_numpy(), cum_points["log2_lq"].to_numpy()],
        [disp["lead_orientation_delta_q1"].to_numpy(), cum_points["orientation"].to_numpy()])
    print(f"\nShared axes (geography_lead_orientation.png + cumulative raw): "
          f"x=({shared_xlim[0]:.2f}, {shared_xlim[1]:.2f})  y=({shared_ylim[0]:.2f}, {shared_ylim[1]:.2f})")

    gtm.plot_lead_orientation(disp, RUN.out("geography_lead_orientation.png"),
                              xlim=shared_xlim, ylim=shared_ylim, figsize=SHARED_FIGSIZE, dpi=140,
                              save_dpi=SHARED_DPI, tight=False)

    for scheme in SCHEMES:
        key = scheme.key or "blocks"
        points = tables[key][tables[key]["plotted"]]
        if scheme.key == "cumulative":
            xlim, ylim = shared_xlim, shared_ylim
        else:
            xlim, ylim = compute_shared_limits([points["log2_lq"].to_numpy()],
                                               [points["orientation"].to_numpy()])
            print(f"{key} raw axes: x=({xlim[0]:.2f}, {xlim[1]:.2f})  y=({ylim[0]:.2f}, {ylim[1]:.2f})")

        plot_raw(points, side, scheme, RUN.out(scheme.suffix("raw")),
                 xlim=xlim, ylim=ylim, figsize=SHARED_FIGSIZE, dpi=SHARED_DPI, tight=False)

        made, skipped = [], []
        for iso3 in sorted(eligible):
            if (points["iso3"] == iso3).any():
                plot_raw_one_country(iso3, points, side, scheme, xlim, ylim,
                                     RUN.out(f"{scheme.by_country_dir}/{iso3}.png"))
                made.append(iso3)
            else:
                skipped.append(iso3)
        print(f"Per-country pages ({key}, raw): {len(made)} written to {scheme.by_country_dir}/")
        if skipped:
            print(f"  {len(skipped)} eligible countries have no team-topic links in any {key} "
                  f"window (no page made): {', '.join(skipped)}")


if __name__ == "__main__":
    RUN = setup()
    main()
