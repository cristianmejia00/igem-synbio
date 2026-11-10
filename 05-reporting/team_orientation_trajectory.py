"""Veteran teams on the country plane: Location Quotient x precedence orientation.

`geography_orientation_trajectory.py` places each country on the plane of its Location
Quotient (x) and its precedence orientation (y), per time window. This script places
the veteran teams of a few countries (COUNTRIES; veterans as classed by
10-team_continuity.ipynb) on the same plane, with each country's own path drawn as the
reference, so a paper can show the countries first and then their teams in one frame.

Per window w and team t (the team analogue of the country quantities):

    log2_lq      = log2( t's share of iGEM teams in w / its university's share of papers in w )
    orientation  = mean delta_q1_years over t's team-topic links whose season is in w

- t's share of iGEM teams = t's seasons in igem.txt in w / all iGEM team-country counts in
  w (the country LQ's denominator, so a team and its country are on one scale).
- Its university's share of papers = papers published in w that list any of t's
  universities / all paper-university counts in w (one per distinct institution listed
  on a paper; the country LQ counts one per distinct country listed on a paper). The
  universities of each team are set by hand in
  00-IGEM_teams_dataset/team_openalex_institutions.csv (OpenAlex institution names).
  A team with no university there, or whose universities have no paper in a window,
  has no LQ for that window and is not drawn there.
- Team-topic links and delta_q1 come from geography_orientation_trajectory.load_links(),
  so a team's orientation uses exactly the links its country's orientation averages.

Two teams of one university (Tsinghua and Tsinghua-A) share the paper side but each
has its own iGEM share, so each sits at its own x.

Time views (SCHEMES): the pooled snapshot (2004-2025) and the three window schemes of
geography_orientation_trajectory.py (blocks, cumulative, rolling). The cumulative
scheme's last window is the snapshot, so the two share axes. Within a scheme all
charts share one set of axes (all three countries and their teams), and every chart
is saved on the same fixed canvas as the country appendix figures.

Inputs : 05/team_continuity.tsv (10-team_continuity.ipynb), 00/igem.txt,
         01/synbio_openalex.txt, joint coords, papers_doc_topics, overlap_precedence_full.tsv,
         00-IGEM_teams_dataset/team_name_identity.csv, team_openalex_institutions.csv
Outputs: assets/<date>/05/team_orientation_<scheme>.tsv      (scheme = snapshot, blocks,
         assets/<date>/05/team_orientation_<scheme>_<ISO3>.png  cumulative, rolling)
         assets/<date>/05/team_orientation_snapshot_all.png   (three countries together)
         assets/<date>/05/team_orientation_<scheme>_by_team/<ISO3>_<team>.png
"""
import re
import sys
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 05-reporting
import geography_orientation_trajectory as got  # noqa: E402
from aux.paths import PROJECT_ROOT  # noqa: E402
from aux.teams import is_placeholder, team_identity  # noqa: E402
from setup_run import setup  # noqa: E402

# Today's run folder (assets/<date>/05/); set by setup() when run as a script.
RUN = None

COUNTRIES = ["CHN", "USA", "FRA"]
TEAM_CLASS = "veteran"
INSTITUTION_FILE = PROJECT_ROOT / "00-IGEM_teams_dataset" / "team_openalex_institutions.csv"

RED, BLUE = got.RED, got.BLUE        # team's overall (snapshot) university LQ > 1 / < 1
INK = "#2b2b29"                      # the country's own path
COUNTRY_MARKER = {"CHN": "o", "USA": "^", "FRA": "s"}
YLABEL = ("Precedence orientation  (mean Δq1 of linked topics, years;\n"
          "lower = linked to iGEM-led topics)")
XLABEL = ("log2 Location Quotient in the window: university (teams), country (dark path)\n"
          "(right = larger share in iGEM than in the literature)")

SNAPSHOT = got.Scheme("snapshot", "all seasons pooled, 2004–2025", [(2004, 2025)])
SCHEMES = [SNAPSHOT] + got.SCHEMES


def scheme_key(scheme):
    return scheme.key or "blocks"


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name)


# ── data ──────────────────────────────────────────────────────────────────────
def load_teams(countries=COUNTRIES, team_class=TEAM_CLASS):
    """The teams to place: one row per team of ``team_class`` in ``countries``."""
    tc = pd.read_csv(RUN.get("05", "team_continuity.tsv"), sep="\t")
    if "name_variants" not in tc.columns:
        raise RuntimeError("05/team_continuity.tsv was made before team_name_identity.csv was "
                           "in use; re-run 05-reporting/10-team_continuity.ipynb first.")
    sel = tc[(tc["class"] == team_class) & tc["country"].isin(countries)]
    return pd.DataFrame({"team": sel["team_key"], "iso3": sel["country"], "n_seasons": sel["n_seasons"],
                         "first": sel["first"], "last": sel["last"]}).reset_index(drop=True)


def load_institutions(path=INSTITUTION_FILE):
    """team identity -> list of OpenAlex institution names (empty list = none known)."""
    t = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = {"name_identity", "openalex_institutions"} - set(t.columns)
    if missing:
        raise ValueError(f"{path.name} is missing column(s) {sorted(missing)}")
    dup = t[t["name_identity"].duplicated(keep=False)]
    if len(dup):
        raise ValueError(f"{path.name} lists a team more than once:\n{dup.to_string(index=False)}")
    return {r.name_identity.strip(): [x.strip() for x in r.openalex_institutions.split(";") if x.strip()]
            for r in t.itertuples()}


def load_team_seasons():
    """UT, team identity and year of every team-season in igem.txt (placeholders removed)."""
    d = pd.read_csv(RUN.get("00", "igem.txt"), sep="\t", usecols=["UT", "AU", "Countries", "Year_y"])
    d = d[~is_placeholder(d["AU"])].copy()
    d["team"] = team_identity(d["AU"], d["Countries"])
    d["year"] = pd.to_numeric(d["Year_y"], errors="coerce")
    return d[["UT", "team", "year"]].reset_index(drop=True)


def load_paper_institution_years():
    """(paper row, year, institution) rows, one per distinct institution listed on a paper."""
    df = pd.read_csv(RUN.get("01", "synbio_openalex.txt"), sep="\t",
                     usecols=["publication_year", "institutions"])
    df["year"] = pd.to_numeric(df["publication_year"], errors="coerce")
    df["_row"] = df.index
    out = df[["year", "_row"]].assign(institution=df["institutions"].astype(str).str.split(";"))
    out = out.explode("institution")
    out["institution"] = out["institution"].str.strip()
    out = out[out["institution"].ne("") & out["institution"].ne("nan") & out["year"].notna()]
    return out.drop_duplicates(["_row", "institution"]).reset_index(drop=True)


# ── per-window quantities ─────────────────────────────────────────────────────
def team_lq_by_window(scheme, teams, seasons, igem_cy, pap_inst, inst_map):
    """University Location Quotient per team and window (rows only where the team took part)."""
    rows = []
    for w in scheme.windows:
        ig_tot = int(igem_cy["year"].between(*w).sum())
        pw = pap_inst[pap_inst["year"].between(*w)]
        pa_tot = len(pw)
        n_seasons = seasons.loc[seasons["year"].between(*w), "team"].value_counts()
        for t in teams.itertuples():
            n_team = int(n_seasons.get(t.team, 0))
            if n_team == 0:
                continue
            inst = inst_map.get(t.team, [])
            n_pap = int(pw.loc[pw["institution"].isin(inst), "_row"].nunique()) if inst else 0
            lq = (n_team / ig_tot) / (n_pap / pa_tot) if n_pap and ig_tot and pa_tot else np.nan
            rows.append({"window": scheme.label(w), "entity": t.team, "iso3": t.iso3,
                         "igem_n": n_team, "papers": n_pap,
                         "lq": round(float(lq), 3) if np.isfinite(lq) else np.nan,
                         "log2_lq": round(float(np.log2(lq)), 3) if np.isfinite(lq) else np.nan})
    return pd.DataFrame(rows)


def team_orientation_by_window(scheme, links, teams):
    """Mean delta_q1 of each team's links per window; ``pooled`` = all teams' links in w."""
    out = []
    for w in scheme.windows:
        lw = links[links["year"].between(*w)]
        g = (lw[lw["team"].isin(set(teams["team"]))].groupby("team")
             .agg(n_links=("delta_q1", "size"), n_linked=("UT", "nunique"),
                  orientation=("delta_q1", "mean"),
                  frac_igem_led=("delta_q1", lambda s: (s < 0).mean()))
             .reset_index().rename(columns={"team": "entity"}))
        g["window"] = scheme.label(w)
        g["pooled"] = round(float(lw["delta_q1"].mean()), 3) if len(lw) else np.nan
        out.append(g)
    df = pd.concat(out, ignore_index=True)
    df["orientation"] = df["orientation"].round(3)
    df["orientation_rel"] = (df["orientation"] - df["pooled"]).round(3)
    df["frac_igem_led"] = df["frac_igem_led"].round(3)
    return df


def country_rows(scheme, links, igem_cy, papers_cy, countries):
    """The countries' own LQ and orientation per window (geography_orientation_trajectory)."""
    df = got.lq_by_window(igem_cy, papers_cy, scheme).merge(
        got.orientation_by_window(links, scheme), on=["window", "iso3"], how="left")
    df = df[df["iso3"].isin(countries)]
    return df.assign(entity=df["iso3"].map(got.country_name)).rename(
        columns={"igem_teams": "igem_n", "n_linked_teams": "n_linked"})


def build_table(scheme, teams, seasons, links, igem_cy, papers_cy, pap_inst, inst_map, countries):
    """Countries and their teams, one row per entity and window."""
    tm = team_lq_by_window(scheme, teams, seasons, igem_cy, pap_inst, inst_map).merge(
        team_orientation_by_window(scheme, links, teams), on=["window", "entity"], how="left")
    tm["kind"] = "team"
    cr = country_rows(scheme, links, igem_cy, papers_cy, countries)
    cr["kind"] = "country"
    df = pd.concat([cr, tm], ignore_index=True)
    bounds = {scheme.label(w): w for w in scheme.windows}
    df["window_start"] = df["window"].map(lambda lab: bounds[lab][0])
    df["window_end"] = df["window"].map(lambda lab: bounds[lab][1])
    df["plotted"] = np.isfinite(df["log2_lq"]) & np.isfinite(df["orientation"])
    cols = ["kind", "iso3", "entity", "window", "window_start", "window_end", "igem_n", "papers",
            "lq", "log2_lq", "n_links", "n_linked", "orientation", "pooled", "orientation_rel",
            "frac_igem_led", "plotted"]
    return df[cols].sort_values(["iso3", "kind", "entity", "window_start"]).reset_index(drop=True)


# ── figures ───────────────────────────────────────────────────────────────────
def _draw_path(ax, g, labels, color, name, *, marker="o", lw=1.3, size=22, zorder=3,
               label_first=True, fontsize=7, fontweight="normal"):
    """One arrowed path (forward in time), styled as the country paths: hollow first point
    (labelled with its window), filled later points, the name at the latest point."""
    g = g.set_index("window").reindex([lab for lab in labels if lab in set(g["window"])])
    xs, ys = g["log2_lq"].to_numpy(), g["orientation"].to_numpy()
    for k in range(len(xs) - 1):
        ax.annotate("", xy=(xs[k + 1], ys[k + 1]), xytext=(xs[k], ys[k]),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, alpha=0.8,
                                    shrinkA=3, shrinkB=3), zorder=zorder)
    if len(xs) > 1:
        ax.scatter(xs[:1], ys[:1], s=size * 1.4, marker=marker, facecolor="white",
                   edgecolor=color, linewidth=1.3, zorder=zorder + 1)
        ax.scatter(xs[1:], ys[1:], s=size, marker=marker, color=color, edgecolor="white",
                   linewidth=0.5, zorder=zorder + 1)
        if label_first:
            ax.annotate(g.index[0], (xs[0], ys[0]), xytext=(3, -9), textcoords="offset points",
                        fontsize=6, color="0.4")
    else:
        ax.scatter(xs, ys, s=size * 1.6, marker=marker, color=color, edgecolor="white",
                   linewidth=0.5, zorder=zorder + 1)
    ax.annotate(name, (xs[-1], ys[-1]), xytext=(5, 3), textcoords="offset points",
                fontsize=fontsize, color=color, fontweight=fontweight, zorder=zorder + 2)


def _finish(ax, fig, title, xlim, ylim, handles, path, footer=None):
    got._finish_axes(ax, YLABEL, title, xlim=xlim, ylim=ylim)
    ax.set_xlabel(XLABEL)
    ax.legend(handles=handles, fontsize=8, frameon=False, loc="best")
    fig.tight_layout(rect=(0, 0.03 if footer else 0, 1, 1))
    if footer:
        fig.text(0.01, 0.008, footer, fontsize=7, color="0.35", ha="left", va="bottom")
    fig.savefig(path, dpi=got.SHARED_DPI)   # fixed canvas, as the country appendix figures
    plt.close(fig)


def _handles(country_marker="s", first=True):
    h = [mlines.Line2D([], [], color=RED, marker="o", ms=5, lw=1.3, label="team: university LQ > 1 (all seasons)"),
         mlines.Line2D([], [], color=BLUE, marker="o", ms=5, lw=1.3, label="team: university LQ < 1 (all seasons)"),
         mlines.Line2D([], [], color=INK, marker=country_marker, ms=6, lw=2.2, label="the country itself")]
    if first:
        h.append(mlines.Line2D([], [], color="0.4", marker="o", ms=5, mfc="white", ls="",
                               label="first window; arrows run forward in time"))
    return h


def plot_country(iso3, table, scheme, side, xlim, ylim, path):
    """All placed teams of one country, with the country's own path."""
    pts = table[table["plotted"] & table["iso3"].eq(iso3)]
    fig, ax = plt.subplots(figsize=got.SHARED_FIGSIZE, dpi=140)
    teams = pts[pts["kind"] == "team"]
    for team, g in teams.groupby("entity"):
        _draw_path(ax, g, scheme.labels, RED if side.get(team, 0) > 0 else BLUE, team,
                   label_first=False, fontsize=6.5)
    country = pts[pts["kind"] == "country"]
    if len(country):
        _draw_path(ax, country, scheme.labels, INK, got.country_name(iso3), marker="s", lw=2.2,
                   size=40, zorder=6, fontsize=9, fontweight="bold")
    title = (f"{got.country_name(iso3)}: {teams['entity'].nunique()} {TEAM_CLASS} teams — "
             f"{scheme.description}")
    _finish(ax, fig, title, xlim, ylim, _handles(first=len(scheme.windows) > 1), path)


def plot_snapshot_all(table, side, xlim, ylim, path):
    """The pooled snapshot of every country in COUNTRIES and its teams, on one chart."""
    pts = table[table["plotted"]]
    fig, ax = plt.subplots(figsize=got.SHARED_FIGSIZE, dpi=140)
    for r in pts[pts["kind"] == "team"].itertuples():
        color = RED if side.get(r.entity, 0) > 0 else BLUE
        ax.scatter(r.log2_lq, r.orientation, s=26, marker=COUNTRY_MARKER.get(r.iso3, "o"),
                   color=color, edgecolor="white", linewidth=0.5, zorder=3)
        ax.annotate(r.entity, (r.log2_lq, r.orientation), xytext=(4, 2), textcoords="offset points",
                    fontsize=5.5, color=color, zorder=4)
    for r in pts[pts["kind"] == "country"].itertuples():
        ax.scatter(r.log2_lq, r.orientation, s=110, marker=COUNTRY_MARKER.get(r.iso3, "s"),
                   color=INK, edgecolor="white", linewidth=0.8, zorder=6)
        ax.annotate(r.entity, (r.log2_lq, r.orientation), xytext=(6, 4), textcoords="offset points",
                    fontsize=9, fontweight="bold", color=INK, zorder=7)
    handles = _handles(first=False)[:2] + [
        mlines.Line2D([], [], color=INK, marker=COUNTRY_MARKER.get(c, "o"), ms=7, ls="",
                      label=f"{got.country_name(c)} (large) and its teams (small)")
        for c in pts["iso3"].drop_duplicates()]
    _finish(ax, fig, f"{TEAM_CLASS.capitalize()} teams and their countries — {SNAPSHOT.description}",
            xlim, ylim, handles, path)


def plot_team(team, iso3, table, scheme, side, xlim, ylim, path):
    """One team's path, with its country's path for reference."""
    pts = table[table["plotted"] & table["iso3"].eq(iso3)]
    fig, ax = plt.subplots(figsize=got.SHARED_FIGSIZE, dpi=140)
    country = pts[pts["kind"] == "country"]
    if len(country):
        _draw_path(ax, country, scheme.labels, INK, got.country_name(iso3), marker="s", lw=2.2,
                   size=40, zorder=3, fontsize=9, fontweight="bold")
    mine = pts[(pts["kind"] == "team") & pts["entity"].eq(team)]
    _draw_path(ax, mine, scheme.labels, RED if side.get(team, 0) > 0 else BLUE, team,
               zorder=6, fontsize=9, fontweight="bold")
    every = table[(table["kind"] == "team") & table["entity"].eq(team)].set_index("window")
    footer = "Linked seasons / university papers per window:  " + "   ·   ".join(
        f"{lab}: {int(every.at[lab, 'n_linked']) if np.isfinite(every.at[lab, 'n_linked']) else 0}"
        f" / {int(every.at[lab, 'papers'])}" if lab in every.index else f"{lab}: —"
        for lab in scheme.labels)
    _finish(ax, fig, f"{team} ({got.country_name(iso3)}) — {scheme.description}", xlim, ylim,
            _handles(), path, footer=footer)


# ── main ──────────────────────────────────────────────────────────────────────
def main(countries=COUNTRIES, team_class=TEAM_CLASS):
    got.RUN = RUN
    teams = load_teams(countries, team_class)
    inst_map = load_institutions()
    seasons = load_team_seasons()
    pap_inst = load_paper_institution_years()
    links = got.load_links().merge(seasons[["UT", "team"]], on="UT", how="left")
    igem_cy = got.load_igem_country_years()
    papers_cy = got.load_paper_country_years()

    # checks on the hand-made institution table
    known = set(pap_inst["institution"])
    not_listed = sorted(set(teams["team"]) - set(inst_map))
    no_inst = sorted(t for t in teams["team"] if t in inst_map and not inst_map[t])
    unknown = sorted({i for t in teams["team"] for i in inst_map.get(t, []) if i not in known})
    print(f"{team_class} teams in {', '.join(countries)}: {len(teams)} "
          f"({teams['iso3'].value_counts().reindex(countries).fillna(0).astype(int).to_dict()})")
    if not_listed:
        print(f"⚠ not in {INSTITUTION_FILE.name} (no LQ, not drawn): {', '.join(not_listed)}")
    if no_inst:
        print(f"  no OpenAlex institution in {INSTITUTION_FILE.name} (no LQ, not drawn): {', '.join(no_inst)}")
    if unknown:
        print(f"⚠ institution names not found in any paper (check the spelling): {unknown}")

    tables = {}
    for scheme in SCHEMES:
        df = build_table(scheme, teams, seasons, links, igem_cy, papers_cy, pap_inst, inst_map, countries)
        df.to_csv(RUN.out(f"team_orientation_{scheme_key(scheme)}.tsv"), sep="\t", index=False)
        tables[scheme_key(scheme)] = df

    snap = tables["snapshot"]
    side = dict(zip(snap.loc[snap["kind"] == "team", "entity"], snap.loc[snap["kind"] == "team", "log2_lq"]))
    placed = snap[(snap["kind"] == "team") & snap["plotted"]]
    print(f"Teams placed on the plane (snapshot): {len(placed)} of {len(teams)}")
    show = snap[snap["plotted"]].sort_values(["iso3", "kind", "log2_lq"], ascending=[True, True, False])
    print(show[["iso3", "kind", "entity", "igem_n", "papers", "log2_lq", "orientation", "n_linked"]]
          .to_string(index=False))

    # Axes: one set per scheme for all charts; snapshot and cumulative share theirs.
    def pts(key):
        return tables[key][tables[key]["plotted"]]
    limits = {}
    for key in ("blocks", "rolling"):
        limits[key] = got.compute_shared_limits([pts(key)["log2_lq"]], [pts(key)["orientation"]])
    limits["snapshot"] = limits["cumulative"] = got.compute_shared_limits(
        [pts("snapshot")["log2_lq"], pts("cumulative")["log2_lq"]],
        [pts("snapshot")["orientation"], pts("cumulative")["orientation"]])

    for scheme in SCHEMES:
        key = scheme_key(scheme)
        xlim, ylim = limits[key]
        for iso3 in countries:
            plot_country(iso3, tables[key], scheme, side, xlim, ylim,
                         RUN.out(f"team_orientation_{key}_{iso3}.png"))
        if key == "snapshot":
            plot_snapshot_all(tables[key], side, xlim, ylim, RUN.out("team_orientation_snapshot_all.png"))
            continue
        n = 0
        for t in placed.itertuples():
            plot_team(t.entity, t.iso3, tables[key], scheme, side, xlim, ylim,
                      RUN.out(f"team_orientation_{key}_by_team/{t.iso3}_{_safe(t.entity)}.png"))
            n += 1
        print(f"{key}: axes x=({xlim[0]:.2f}, {xlim[1]:.2f}) y=({ylim[0]:.2f}, {ylim[1]:.2f}); "
              f"{len(countries)} country charts, {n} team pages")
    print(f"Saved → {RUN.dir}/team_orientation_*")
    return tables


if __name__ == "__main__":
    RUN = setup()
    main()
