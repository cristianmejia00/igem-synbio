"""Does iGEM activity in a topic precede growth of the literature in that topic?

A regression version of the precedence result (`06-density_comparison`, `overlap_precedence_full.tsv`).
The precedence table compares, once per topic, the first-quartile year of the iGEM teams
near the topic with that of its papers. Here the same team–topic neighbourhood is turned
into a topic × year panel, and three questions are asked of it with Poisson regressions
(PPML) that hold fixed each topic's overall size (topic fixed effects) and each year's
overall output (year fixed effects):

1. Granger-style panel. Does the number of iGEM teams near topic k in the previous three
   years predict topic k's papers this year (beyond its usual share of that year's papers)?
   And does the reverse hold: do the topic's papers in the previous three years predict
   iGEM teams? Two tests decide whether "teams first" is more than a shared upswing:
     - a lead (placebo) term — teams in the *next* three years; if future teams predict
       today's papers as strongly as past teams do, the two simply rise together;
     - topic-specific linear trends — a topic heating up in both communities at once.
2. Event study around each topic's first iGEM team. Papers per year in the topic, by year
   relative to the first team's season, against topics with no team (yet). Run as a
   two-way fixed-effects (TWFE) event study and as a stacked event study (one stack per
   arrival year, each with clean controls), which avoids the bias of TWFE event studies
   under staggered timing.
3. Trend break. In the stacked sample: the slope of papers before the arrival, the slope
   after, and the jump at arrival. The question for "iGEM pulls the literature" is whether
   the slope changes, not whether papers are higher afterwards.

Team–topic links (two rules, every analysis is run under both)
  map        the neighbourhood rule of the precedence table and geography_topic_matrix.py: a team
             is linked to paper topic k if it lies within RADIUS_MULT x the median distance of
             k's papers from their median centre on the joint UMAP. Unlike the precedence table it
             is applied to all paper topics, not only the overlap zone: restricting to topics that
             have teams would select on the treatment. A team can link to several topics.
  embedding  each team is linked to the one paper topic whose centroid (mean normalised
             sentence embedding of its papers) is most similar to the team's own embedding — the
             same 384-d model embeds both corpora. Independent of the 2-D projection.

Variables (topic k, year t)
  papers      papers of topic k published in t (outlier papers, topic -1, are not counted;
              robustness: each is assigned to its nearest topic centroid)
  teams       linked iGEM team-seasons in t (iGEM HQ placeholder teams removed)
  teams_lag   teams in t-3..t-1;  teams_lead: t+1..t+3;  papers_lag / papers_lead likewise
  regressors enter as log(1 + count), so a coefficient b means: doubling (1 + teams) goes
  with exp(b ln 2) - 1 more papers.
Samples: iGEM starts in 2004 so teams before 2004 are true zeros; the paper corpus also starts
in 2004, so any specification with papers_lag starts in 2007; specifications with a lead end in
2022 (leads need 2025). Standard errors are clustered by topic.

Inputs : 01/synbio_openalex.txt, 00/igem.txt, 02/papers_doc_topics.txt,
         02/{papers,teams}_embeddings.npy, 05/joint_umap_{papers,teams}_xy.tsv,
         05/overlap_precedence_full.tsv (overlap-topic robustness subset)
Outputs: assets/<date>/05/regression_topic_panel.tsv     topic x year panel, both link rules
         assets/<date>/05/regression_topic_granger.tsv   every Granger/lead/trend specification
         assets/<date>/05/regression_topic_event.tsv     event-study coefficients
         assets/<date>/05/regression_topic_break.tsv     pre/post slopes and jump (stacked)
         assets/<date>/05/regression_topic_event.png     stacked event study, both link rules

Run:  python regression_topic_panel.py            (from 05-reporting/)
      python regression_topic_panel.py --check    also verify the estimator against statsmodels
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 05-reporting, for setup_run / aux
from aux.regression import ppml_hdfe  # noqa: E402
from aux.teams import is_placeholder  # noqa: E402
from geography_topic_matrix import RADIUS_MULT  # noqa: E402
from setup_run import setup  # noqa: E402

RUN = None

FIRST_YEAR, LAST_YEAR = 2004, 2025
WIN = 3                          # lag / lead window, years
LAG_START = FIRST_YEAR + WIN     # first year with a full papers_lag window
LEAD_END = LAST_YEAR - WIN       # last year with a full teams_lead window

EVENT_TWFE = (-6, 8)             # binned endpoints
EVENT_STACK = (-5, 6)            # window of each stack (needs full window inside the data)
ARRIVAL_RULES = {"first": 1, "third": 3}   # treated from the season of the 1st / 3rd linked team

BLUE, ORANGE = "#257de0", "#f47230"        # categorical slots 1-2 (dataviz reference palette)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


# ── data ──────────────────────────────────────────────────────────────────────
def load():
    papers = pd.read_csv(RUN.get("01", "synbio_openalex.txt"), sep="\t",
                         usecols=["id", "publication_year"])
    topics = pd.read_csv(RUN.get("02", "papers_doc_topics.txt"), sep="\t")
    pxy = pd.read_csv(RUN.get("05", "joint_umap_papers_xy.tsv"), sep="\t")
    teams = pd.read_csv(RUN.get("00", "igem.txt"), sep="\t", usecols=["UT", "AU", "Year_y"])
    txy = pd.read_csv(RUN.get("05", "joint_umap_teams_xy.tsv"), sep="\t")
    for a, b, key in [(papers, topics, "id"), (papers, pxy, "id"), (teams, txy, "UT")]:
        if not (a[key].to_numpy() == b[key].to_numpy()).all():
            raise ValueError(f"row order of {key} differs between inputs")
    papers = papers.assign(topic=topics["topic"].to_numpy(), x=pxy["x"].to_numpy(),
                           y=pxy["y"].to_numpy(), year=papers["publication_year"].astype(int))
    teams = teams.assign(x=txy["x"].to_numpy(), y=txy["y"].to_numpy(),
                         year=pd.to_numeric(teams["Year_y"], errors="coerce"))
    pe = np.load(RUN.get("02", "papers_embeddings.npy"))
    te = np.load(RUN.get("02", "teams_embeddings.npy"))
    if len(pe) != len(papers) or len(te) != len(teams):
        raise ValueError("embeddings and datasets differ in length")
    pe = pe / np.linalg.norm(pe, axis=1, keepdims=True)
    te = te / np.linalg.norm(te, axis=1, keepdims=True)

    keep = ~is_placeholder(teams["AU"]) & teams["year"].notna()
    print(f"Teams: {len(teams):,} seasons, {int((~keep).sum())} dropped (placeholders / no year)")
    teams, te = teams[keep].reset_index(drop=True), te[keep.to_numpy()]
    teams["year"] = teams["year"].astype(int)
    papers = papers[papers["year"].between(FIRST_YEAR, LAST_YEAR)]
    pe = pe[papers.index.to_numpy()]
    papers = papers.reset_index(drop=True)
    print(f"Papers: {len(papers):,} ({FIRST_YEAR}-{LAST_YEAR}), "
          f"{int((papers['topic'] < 0).sum()):,} outliers (topic -1)")
    return papers, pe, teams, te


def topic_centroids(papers, pe):
    ks = np.sort(papers.loc[papers["topic"] >= 0, "topic"].unique())
    C = np.vstack([pe[(papers["topic"] == k).to_numpy()].mean(0) for k in ks])
    return ks, C / np.linalg.norm(C, axis=1, keepdims=True)


def links_map(papers, teams):
    """(topic, UT, year) for every team inside a paper topic's map neighbourhood."""
    tree = cKDTree(teams[["x", "y"]].to_numpy())
    rows = []
    for k, g in papers[papers["topic"] >= 0].groupby("topic"):
        pts = g[["x", "y"]].to_numpy()
        cx, cy = np.median(pts[:, 0]), np.median(pts[:, 1])
        rad = np.median(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)) * RADIUS_MULT
        for i in tree.query_ball_point([cx, cy], rad):
            rows.append((int(k), teams.at[i, "UT"], int(teams.at[i, "year"])))
    return pd.DataFrame(rows, columns=["topic", "UT", "year"])


def links_embedding(teams, te, ks, C):
    """(topic, UT, year): each team to its most similar paper-topic centroid."""
    sim = te @ C.T
    return pd.DataFrame({"topic": ks[sim.argmax(1)].astype(int), "UT": teams["UT"].to_numpy(),
                         "year": teams["year"].to_numpy(), "similarity": sim.max(1).round(4)})


def reassign_outliers(papers, pe, ks, C):
    """Topic of each paper, with outliers (-1) moved to their most similar topic centroid."""
    t = papers["topic"].to_numpy().copy()
    out = t < 0
    t[out] = ks[(pe[out] @ C.T).argmax(1)]
    return t


# ── panel ─────────────────────────────────────────────────────────────────────
def _matrix(df, topics, value_years):
    m = df.groupby(["topic", "year"]).size().unstack(fill_value=0)
    return m.reindex(index=topics, columns=value_years, fill_value=0)


def _window(M, a, b):
    """Sum of columns t+a .. t+b for every t (years outside the matrix count as 0)."""
    return sum(M.shift(-lag, axis=1, fill_value=0) for lag in range(a, b + 1))


def build_panel(paper_topics, paper_years, links, topics):
    years = list(range(FIRST_YEAR - WIN, LAST_YEAR + WIN + 1))
    P = _matrix(pd.DataFrame({"topic": paper_topics, "year": paper_years}).query("topic >= 0"),
                topics, years)
    T = _matrix(links, topics, years)
    parts = {"papers": P, "teams": T,
             "teams_lag": _window(T, -WIN, -1), "teams_lead": _window(T, 1, WIN),
             "papers_lag": _window(P, -WIN, -1), "papers_lead": _window(P, 1, WIN)}
    d = pd.concat({k: v.stack() for k, v in parts.items()}, axis=1)
    d.index.names = ["topic", "year"]
    d = d.reset_index()
    d = d[d["year"].between(FIRST_YEAR, LAST_YEAR)].reset_index(drop=True)
    for c in ["teams_lag", "teams_lead", "papers_lag", "papers_lead"]:
        d[f"l_{c}"] = np.log1p(d[c])
    d["any_teams_lag"] = (d["teams_lag"] > 0).astype(float)
    d["any_teams_lead"] = (d["teams_lead"] > 0).astype(float)
    d["trend"] = d["year"] - 2015.0
    return d


def arrival_years(links, n):
    """Season in which each topic reaches its n-th linked team."""
    c = links.groupby(["topic", "year"]).size().groupby(level=0).cumsum().rename("cum").reset_index()
    return c[c["cum"] >= n].groupby("topic")["year"].min()


# ── estimation ────────────────────────────────────────────────────────────────
GRANGER_SPECS = [
    # (spec, equation, outcome, regressors, sample years, topic trends)
    ("G1", "teams -> papers", "papers", ["l_teams_lag"], (LAG_START, LAST_YEAR), False),
    ("G2", "teams -> papers", "papers", ["l_teams_lag", "l_teams_lead"], (LAG_START, LEAD_END), False),
    ("G3", "teams -> papers", "papers", ["l_teams_lag", "l_teams_lead", "l_papers_lag"], (LAG_START, LEAD_END), False),
    ("G4", "teams -> papers", "papers", ["l_teams_lag", "l_teams_lead"], (LAG_START, LEAD_END), True),
    ("R1", "papers -> teams", "teams", ["l_papers_lag"], (LAG_START, LAST_YEAR), False),
    ("R2", "papers -> teams", "teams", ["l_papers_lag", "l_papers_lead"], (LAG_START, LEAD_END), False),
    ("R3", "papers -> teams", "teams", ["l_papers_lag", "l_papers_lead", "l_teams_lag"], (LAG_START, LEAD_END), False),
    ("R4", "papers -> teams", "teams", ["l_papers_lag", "l_papers_lead"], (LAG_START, LEAD_END), True),
]
SPEC_NOTES = {
    "G1": "past teams only", "G2": "+ lead (placebo)", "G3": "+ lead + own past papers",
    "G4": "+ lead, topic linear trends", "R1": "past papers only", "R2": "+ lead (placebo)",
    "R3": "+ lead + own past teams", "R4": "+ lead, topic linear trends",
    "B1": "G2, outliers reassigned", "B2": "G2, overlap topics only", "B3": "G2, any team (0/1)",
    "B4": "G1, 2007-2024 (no 2025)",
}


def fit(d, y, xs, years, trends=False):
    s = d[d["year"].between(*years)]
    slopes = [("topic", "trend")] if trends else None
    return ppml_hdfe(s, y, xs, fe=["topic", "year"], cluster="topic", slopes=slopes)


def granger_table(panels, panel_reassigned, overlap_topics):
    rows = []

    def add(spec, rule, equation, res, years, trends):
        tab = res.table()
        # lag - lead: the test of temporal order (> 0 = the past predicts more than the future)
        lag = [t for t in tab.index if t.endswith("_lag") and ("teams" in t) == ("teams" in equation.split()[0])]
        lead = [t for t in tab.index if t.endswith("_lead")]
        if lag and lead:
            tab.loc[f"{lag[0]} - {lead[0]}"] = pd.Series(res.contrast(lag[0], lead[0]))
        for term, r in tab.iterrows():
            rows.append({"spec": spec, "note": SPEC_NOTES[spec], "link_rule": rule, "equation": equation,
                         "term": term, **r.round(4).to_dict(), "years": f"{years[0]}-{years[1]}",
                         "topic_trends": trends, "n_obs": res.n_obs, "n_topics": res.n_clusters,
                         "converged": res.converged})

    for rule, d in panels.items():
        for spec, eq, y, xs, years, trends in GRANGER_SPECS:
            add(spec, rule, eq, fit(d, y, xs, years, trends), years, trends)
        g2 = (["l_teams_lag", "l_teams_lead"], (LAG_START, LEAD_END))
        add("B1", rule, "teams -> papers", fit(panel_reassigned[rule], "papers", *g2), g2[1], False)
        add("B2", rule, "teams -> papers",
            fit(d[d["topic"].isin(overlap_topics)], "papers", *g2), g2[1], False)
        add("B3", rule, "teams -> papers",
            fit(d, "papers", ["any_teams_lag", "any_teams_lead"], g2[1]), g2[1], False)
        add("B4", rule, "teams -> papers",
            fit(d, "papers", ["l_teams_lag"], (LAG_START, LAST_YEAR - 1)), (LAG_START, LAST_YEAR - 1), False)
    return pd.DataFrame(rows)


def _event_dummies(d, lo, hi, treated_mask):
    cols = []
    for e in range(lo, hi + 1):
        if e == -1:
            continue
        c = f"e{e:+d}"
        d[c] = ((d["e"] == e) & treated_mask).astype(float)
        cols.append(c)
    return cols


def event_twfe(d, arrival):
    lo, hi = EVENT_TWFE
    s = d.merge(arrival.rename("E"), left_on="topic", right_index=True, how="left")
    treated = s["E"].notna()
    s["e"] = (s["year"] - s["E"]).clip(lo, hi)
    cols = _event_dummies(s, lo, hi, treated)
    return ppml_hdfe(s, "papers", cols, fe=["topic", "year"], cluster="topic")


def stack(d, arrival):
    """Stacked sample: one stack per arrival year g with full window inside the data;
    controls are topics never treated or treated only after the stack's window."""
    lo, hi = EVENT_STACK
    never = set(d["topic"].unique()) - set(arrival.index)
    out = []
    for g in sorted(arrival.unique()):
        if g + lo < FIRST_YEAR or g + hi > LAST_YEAR:
            continue
        tr = set(arrival[arrival == g].index)
        ctrl = never | set(arrival[arrival > g + hi].index)
        s = d[d["topic"].isin(tr | ctrl) & d["year"].between(g + lo, g + hi)].copy()
        s["treated"] = s["topic"].isin(tr)
        s["e"] = s["year"] - g
        s["stack"] = g
        out.append(s)
    s = pd.concat(out, ignore_index=True)
    s["stack_topic"] = s["stack"].astype(str) + "_" + s["topic"].astype(str)
    s["stack_year"] = s["stack"].astype(str) + "_" + s["year"].astype(str)
    return s


def event_stacked(s):
    lo, hi = EVENT_STACK
    s = s.copy()
    cols = _event_dummies(s, lo, hi, s["treated"])
    return ppml_hdfe(s, "papers", cols, fe=["stack_topic", "stack_year"], cluster="topic")


def trend_break(s):
    """Treated topics' slope before arrival, change in slope after, and jump at arrival."""
    s = s.copy()
    tr = s["treated"].astype(float)
    s["pre_slope"] = tr * s["e"]                         # slope over the whole window...
    s["slope_change"] = tr * s["e"].clip(lower=0)        # ...plus the extra slope from e = 0
    s["jump"] = tr * (s["e"] >= 0)
    return ppml_hdfe(s, "papers", ["pre_slope", "slope_change", "jump"],
                     fe=["stack_topic", "stack_year"], cluster="topic")


def event_tables(panels, links):
    ev, br = [], []
    for rule, d in panels.items():
        for arr_name, n in ARRIVAL_RULES.items():
            arrival = arrival_years(links[rule], n)
            n_treated = len(arrival)
            n_never = d["topic"].nunique() - n_treated
            res = event_twfe(d, arrival)
            for term, r in res.table().iterrows():
                ev.append({"design": "twfe", "link_rule": rule, "arrival": arr_name,
                           "e": int(term[1:]), **r.round(4).to_dict(), "n_obs": res.n_obs,
                           "n_treated": n_treated, "n_never": n_never})
            s = stack(d, arrival)
            n_stack_treated = s.loc[s["treated"], ["stack", "topic"]].drop_duplicates().shape[0]
            res = event_stacked(s)
            for term, r in res.table().iterrows():
                ev.append({"design": "stacked", "link_rule": rule, "arrival": arr_name,
                           "e": int(term[1:]), **r.round(4).to_dict(), "n_obs": res.n_obs,
                           "n_treated": n_stack_treated, "n_never": n_never,
                           "stacks": f"{s['stack'].min()}-{s['stack'].max()}"})
            res = trend_break(s)
            for term, r in res.table().iterrows():
                br.append({"link_rule": rule, "arrival": arr_name, "term": term,
                           **r.round(4).to_dict(), "n_obs": res.n_obs, "n_treated": n_stack_treated})
    for e_ref in ("twfe", "stacked"):       # reference period, for plotting / reading
        for rule in panels:
            for arr_name in ARRIVAL_RULES:
                ev.append({"design": e_ref, "link_rule": rule, "arrival": arr_name, "e": -1,
                           "coef": 0.0, "se": 0.0, "z": np.nan, "p": np.nan, "ci_lo": 0.0, "ci_hi": 0.0})
    ev = pd.DataFrame(ev).sort_values(["design", "link_rule", "arrival", "e"]).reset_index(drop=True)
    return ev, pd.DataFrame(br)


# ── figure ────────────────────────────────────────────────────────────────────
def plot_event(ev, path):
    lo, hi = EVENT_STACK
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True, dpi=150)
    series = [("map", "Map neighbourhood", BLUE, -0.12), ("embedding", "Nearest topic (embedding)", ORANGE, 0.12)]
    for ax, (arr, title) in zip(axes, [("first", "From the topic's first iGEM team"),
                                       ("third", "From the topic's third iGEM team")]):
        ax.axhline(0, color=INK2, lw=1)
        ax.axvline(-0.5, color=INK2, lw=1, ls=(0, (4, 3)))
        for rule, label, color, dx in series:
            g = ev[(ev["design"] == "stacked") & (ev["link_rule"] == rule) & (ev["arrival"] == arr)]
            g = g[g["e"].between(lo, hi)].sort_values("e")
            ax.vlines(g["e"] + dx, g["ci_lo"], g["ci_hi"], color=color, lw=2, alpha=0.55)
            ax.plot(g["e"] + dx, g["coef"], color=color, lw=2, marker="o", ms=6,
                    mec="white", mew=1.5, label=label, zorder=3)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.set_xlabel("Years relative to arrival (0 = the arrival season)", color=INK2)
        ax.set_xticks(range(lo, hi + 1))
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(colors=INK2)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(GRID)
    axes[0].set_ylabel("Papers in the topic vs. year −1\n(log points; 0.2 ≈ +22%)", color=INK2)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK)
    fig.suptitle("Papers in a topic around the arrival of iGEM teams — stacked event study, "
                 "Poisson, 95% CI clustered by topic", fontsize=11.5, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {path}")


# ── checks ────────────────────────────────────────────────────────────────────
def check_against_statsmodels(d):
    """Same coefficients as a Poisson GLM with dummy columns (spec G2, map rule)."""
    import statsmodels.api as sm
    s = d[d["year"].between(LAG_START, LEAD_END)].reset_index(drop=True)
    xs = ["l_teams_lag", "l_teams_lead"]
    ours = ppml_hdfe(s, "papers", xs, fe=["topic", "year"], cluster="topic")
    keep = s.groupby("topic")["papers"].transform("sum") > 0
    s = s[keep].reset_index(drop=True)
    X = pd.concat([s[xs], pd.get_dummies(s[["topic", "year"]].astype(str), drop_first=True, dtype=float)], axis=1)
    ref = sm.GLM(s["papers"], sm.add_constant(X), family=sm.families.Poisson()).fit(
        cov_type="cluster", cov_kwds={"groups": s["topic"].to_numpy()})
    print("\nCheck against statsmodels (G2, map):")
    print(pd.DataFrame({"ours_coef": ours.coef, "sm_coef": ref.params[xs],
                        "ours_se": ours.se, "sm_se": ref.bse[xs]}).round(5).to_string())
    assert np.allclose(ours.coef, ref.params[xs], atol=1e-5), "coefficients differ from statsmodels"


# ── main ──────────────────────────────────────────────────────────────────────
def main(check=False):
    papers, pe, teams, te = load()
    ks, C = topic_centroids(papers, pe)
    links = {"map": links_map(papers, teams), "embedding": links_embedding(teams, te, ks, C)}
    for rule, lk in links.items():
        print(f"Links ({rule}): {len(lk):,} team-topic links, {lk['UT'].nunique():,} teams, "
              f"{lk['topic'].nunique()} of {len(ks)} topics with >= 1 team")

    years = papers["year"].to_numpy()
    reassigned = reassign_outliers(papers, pe, ks, C)
    panels = {r: build_panel(papers["topic"].to_numpy(), years, lk, ks) for r, lk in links.items()}
    panel_re = {r: build_panel(reassigned, years, lk, ks) for r, lk in links.items()}

    out = pd.concat([d.assign(link_rule=r) for r, d in panels.items()], ignore_index=True)
    out[["link_rule", "topic", "year", "papers", "teams", "teams_lag", "teams_lead",
         "papers_lag", "papers_lead"]].to_csv(RUN.out("regression_topic_panel.tsv"), sep="\t", index=False)

    if check:
        check_against_statsmodels(panels["map"])

    prec = pd.read_csv(RUN.get("05", "overlap_precedence_full.tsv"), sep="\t")
    granger = granger_table(panels, panel_re, set(prec["topic"].astype(int)))
    granger.to_csv(RUN.out("regression_topic_granger.tsv"), sep="\t", index=False)
    print("\nGranger / lead / trend specifications (coef, se) — log(1 + count) regressors:")
    wide = granger.assign(cell=granger["coef"].map("{:+.3f}".format) + " (" + granger["se"].map("{:.3f}".format) + ")")
    print(wide.pivot_table(index=["spec", "note", "term"], columns="link_rule", values="cell",
                           aggfunc="first").to_string())

    ev, br = event_tables(panels, links)
    ev.to_csv(RUN.out("regression_topic_event.tsv"), sep="\t", index=False)
    br.to_csv(RUN.out("regression_topic_break.tsv"), sep="\t", index=False)
    print("\nStacked event study (coef by event year):")
    st = ev[ev["design"] == "stacked"]
    print(st.pivot_table(index=["link_rule", "arrival"], columns="e", values="coef").round(2).to_string())
    print("\nTrend break (stacked):")
    print(br[["link_rule", "arrival", "term", "coef", "se", "p", "n_treated"]].to_string(index=False))
    plot_event(ev, RUN.out("regression_topic_event.png"))


if __name__ == "__main__":
    RUN = setup()
    main(check="--check" in sys.argv)
