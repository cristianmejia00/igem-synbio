"""Slide decks for the team-level analysis (05-reporting notebooks 10 and 11).

Builds two decks from the results in ``assets/<date>/05/`` and writes them to
``assets/<date>/06/`` (today's run folder; see ``run_paths.py``):

  team_level_analysis.pptx            notebook 10: which teams come back season after season
  team_level_analysis_quadrants.pptx  notebook 11: the veteran teams of a few countries on the
                                      Location Quotient x precedence-orientation plane

Every number on the slides is read from the notebooks' TSVs, so re-running the notebooks and
then this script rebuilds both decks. The style follows the earlier decks
(``trajectories_appendix.pptx``): Cambria titles, Calibri text, dark title slide.

Run from the repo root:  python 06-deliverables/team_slides.py
"""
import sys
from datetime import date
from pathlib import Path

import pandas as pd
from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "05-reporting"))
from run_paths import open_run  # noqa: E402
import geography_lq  # noqa: E402  (country names)
from aux.teams import is_placeholder, load_identity_table  # noqa: E402
import team_orientation_trajectory as tot  # noqa: E402

RUN = None   # set in main()

# ── style (as in the earlier decks) ───────────────────────────────────────────
INK, MUTED, PALE, BORDER, BAND, WHITE = "1F2A33", "6B7A86", "9AA7B2", "D5DBE0", "F3F5F7", "FFFFFF"
SUBTLE = "CADCFC"                       # text on the dark title slide
RED, BLUE, BAR = "B2182B", "2166AC", "2A78D6"
HOME, AWAY = "256ABF", "D9541F"
TITLE_FONT, BODY_FONT = "Cambria", "Calibri"
SLIDE_W, SLIDE_H = Emu(12192000), Emu(6858000)
LEFT, WIDTH = Emu(457200), Emu(11277295)
FOOTER_Y, FOOTER_H = Emu(6473952), Emu(256032)
IN = 914400                             # EMU per inch

COUNTRY_NAME = {**geography_lq.ISO3_TO_NAME, "USA": "United States"}
TODAY = date.today().strftime("%-d %B %Y")


def B(t, **kw):
    """A bold run."""
    return (t, {"bold": True, **kw})


def C(t, color, bold=True):
    """A coloured (bold) run."""
    return (t, {"bold": bold, "color": color})


def new_deck():
    prs = Presentation()
    prs.slide_width, prs.slide_height = SLIDE_W, SLIDE_H
    return prs


def blank(prs, dark=False):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    if dark:
        slide.background.fill.solid()
        slide.background.fill.fore_color.rgb = RGBColor.from_string(INK)
    return slide


def text(slide, x, y, w, h, paras, size=13, color=INK, font=BODY_FONT, bold=False,
         space_after=6, align=None):
    """A text box; ``paras`` is a list of strings or of [(text, {bold, color, size}), …] runs."""
    box = slide.shapes.add_textbox(Emu(x), Emu(y), Emu(w), Emu(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.space_after = Pt(space_after)
        if align:
            para.alignment = align
        for t, o in ([(p, {})] if isinstance(p, str) else p):
            r = para.add_run()
            r.text = t
            r.font.name = o.get("font", font)
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.color.rgb = RGBColor.from_string(o.get("color", color))
    return box


def title(slide, t, sub=None, size=30, x=LEFT, w=WIDTH):
    text(slide, x, 320040, w, 640080, [t], size=size, font=TITLE_FONT, bold=True)
    if sub:
        text(slide, x, 960120, w, 320040, [sub], size=13, color=MUTED)


def footer(slide, t, dark=False):
    text(slide, LEFT, FOOTER_Y, WIDTH, FOOTER_H, [t], size=9, color=PALE if dark else MUTED)


def picture(slide, path, x, y, w, h):
    """The image at ``path`` fitted inside the box (aspect kept), centred horizontally, top-aligned."""
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = int(iw * scale), int(ih * scale)
    return slide.shapes.add_picture(str(path), Emu(x + (w - pw) // 2), Emu(y), Emu(pw), Emu(ph))


def _cell_border(cell, color=BORDER, width=6350):
    """Thin borders on all four sides. The line elements must come before the cell fill
    in <a:tcPr> (schema order), or PowerPoint asks to repair the file."""
    tcPr = cell._tc.get_or_add_tcPr()
    for i, tag in enumerate(("a:lnL", "a:lnR", "a:lnT", "a:lnB")):
        ln = etree.Element(qn(tag), w=str(width), cap="flat", cmpd="sng", algn="ctr")
        fill = etree.SubElement(ln, qn("a:solidFill"))
        etree.SubElement(fill, qn("a:srgbClr"), val=color)
        etree.SubElement(ln, qn("a:prstDash"), val="solid")
        tcPr.insert(i, ln)


def table(slide, rows, x, y, col_widths, row_h=502920, size=12, margin=73152, align_right=()):
    """A table: header row on ink, body rows banded, thin light borders."""
    n_rows, n_cols = len(rows), len(rows[0])
    frame = slide.shapes.add_table(n_rows, n_cols, Emu(x), Emu(y),
                                   Emu(sum(col_widths)), Emu(row_h * n_rows))
    tbl = frame.table
    style = tbl._tbl.tblPr.find(qn("a:tableStyleId"))
    if style is not None:
        tbl._tbl.tblPr.remove(style)
    tbl.first_row = tbl.horz_banding = False
    for j, cw in enumerate(col_widths):
        tbl.columns[j].width = Emu(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Emu(row_h)
        for j, value in enumerate(row):
            cell = tbl.cell(i, j)
            cell.margin_left = cell.margin_right = cell.margin_top = cell.margin_bottom = Emu(margin)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor.from_string(INK if i == 0 else (BAND if i % 2 else WHITE))
            tf = cell.text_frame
            tf.word_wrap = True
            para = tf.paragraphs[0]
            if j in align_right and i > 0:
                para.alignment = PP_ALIGN.RIGHT
            r = para.add_run()
            r.text = str(value)
            r.font.name, r.font.size = BODY_FONT, Pt(size)
            r.font.bold = i == 0
            r.font.color.rgb = RGBColor.from_string(WHITE if i == 0 else INK)
            _cell_border(cell)
    return frame


def column_chart(slide, categories, values, x, y, w, h, name="Teams"):
    data = CategoryChartData()
    data.categories = categories
    data.add_series(name, values)
    chart = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Emu(x), Emu(y), Emu(w), Emu(h), data).chart
    chart.has_legend = False
    plot = chart.plots[0]
    plot.gap_width = 60
    plot.has_data_labels = True
    labels = plot.data_labels
    labels.number_format, labels.number_format_is_linked = "#,##0", False
    labels.position = XL_LABEL_POSITION.OUTSIDE_END
    labels.font.size, labels.font.name = Pt(14), BODY_FONT
    labels.font.color.rgb = RGBColor.from_string(INK)
    series = plot.series[0]
    series.format.fill.solid()
    series.format.fill.fore_color.rgb = RGBColor.from_string(BAR)
    for axis in (chart.category_axis, chart.value_axis):
        axis.tick_labels.font.size, axis.tick_labels.font.name = Pt(11), BODY_FONT
        axis.tick_labels.font.color.rgb = RGBColor.from_string(MUTED)
        axis.format.line.color.rgb = RGBColor.from_string("E1E0D9")
    chart.value_axis.has_major_gridlines = True
    chart.value_axis.major_gridlines.format.line.color.rgb = RGBColor.from_string("E1E0D9")
    return chart


def marker(slide, x, y, color, size=310896):
    sq = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Emu(x), Emu(y), Emu(size), Emu(size))
    sq.fill.solid()
    sq.fill.fore_color.rgb = RGBColor.from_string(color)
    sq.line.fill.background()
    return sq


def src(name):
    """Path of a 05 result in today's run (copied from the newest earlier run if missing)."""
    return RUN.get("05", name)


# ── deck 1: team-level analysis (notebook 10) ─────────────────────────────────
def team_level_deck(path):
    tc = pd.read_csv(src("team_continuity.tsv"), sep="\t")
    loy = pd.read_csv(src("team_continuity_loyalty.tsv"), sep="\t", index_col=0)
    part = pd.read_csv(RUN.get("00", "igem_participation.tsv"), sep="\t")
    placeholders = int(is_placeholder(part["Team"]).sum())
    part = part[~is_placeholder(part["Team"])]
    names = load_identity_table()
    n_teams, n_seasons, n_abstract = len(tc), len(part), int(part["has_abstract"].sum())
    counts = tc["class"].value_counts()
    n_vet = int(counts.get("veteran", 0))
    multi = tc[tc["name_variants"].str.contains(" / ", regex=False)]
    foot = (f"Run {RUN.date} · 05-reporting/10-team_continuity.ipynb · source: iGEM team registry "
            f"(00/igem_participation.tsv) · team names: 00-IGEM_teams_dataset/team_name_identity.csv")

    prs = new_deck()
    # 1 · title
    s = blank(prs, dark=True)
    text(s, LEFT, 1828800, WIDTH, 1097280, ["Team-level analysis"], size=48, font=TITLE_FONT,
         bold=True, color=WHITE)
    text(s, LEFT, 2971800, WIDTH, 548640, ["iGEM teams that take part season after season, 2004–2025"],
         size=20, color=SUBTLE)
    text(s, LEFT, 3840480, WIDTH, 411480, [TODAY], size=16, color=PALE)
    footer(s, foot, dark=True)

    # 2 · what a team is
    s = blank(prs)
    title(s, "What is a team, and where the data comes from")
    text(s, LEFT, 1234440, 5394960, 4937760, [
        [B("A new registration every season. "),
         ("iGEM gives a team a new ID each year it competes, and a returning team can change its "
          "spelling or its name. Which registered names belong to one team is set in a hand-checked "
          f"table: {len(names):,} registered names belong to {n_teams:,} teams.", {})],
        [B("Source. "),
         (f"The iGEM team registry: every accepted, non-high-school team, 2004–2025 — "
          f"{n_seasons:,} team-seasons from {n_teams:,} teams. Seasons without a project abstract are "
          f"kept, so a team's history has no false gaps; {n_abstract:,} team-seasons have an abstract "
          "and a place on the topic map.", {})],
        [B("Excluded. "),
         (f"High-school teams, withdrawn or disqualified teams, and iGEM Headquarters' demo "
          f"registrations (“Example”, {placeholders} team-seasons).", {})],
        [B("Renamed teams are merged. "),
         ("A team that changed its name counts as one team, e.g. Paris → Paris_Liliane_Bettencourt → "
          "Paris_Bettencourt → Paris-Bettencourt. The merges are being checked by hand; "
          "a few may still change.", {})],
    ], size=14, space_after=12)
    show = ["Paris-Bettencourt", "Toulouse-INSA-UT", "Sorbonne University", "BGU_Israel", "UIUC_Illinois"]
    rows = [["Team", "Names found in the registry"]]
    for team in show:
        r = multi[multi["team"] == team]
        if len(r):
            v = r["name_variants"].iloc[0].replace(" / ", " · ")
            if team == "UIUC_Illinois":
                v += " (both registered in 2012 — counted as one season)"
            rows.append([team, v])
    text(s, 6309360, 1234440, 5425135, 457200,
         [[B(f"Name variants treated as one team ({len(multi)} teams have more than one)")]], size=14)
    table(s, rows, 6309360, 1783080, [1600200, 3824935], size=12)
    footer(s, foot)

    # 3 · four types
    s = blank(prs)
    title(s, "Four types of team, by how often they took part", f"Counts of teams, 2004–2025 ({n_teams:,} teams)")
    classes = ["one-off", "occasional", "recurring", "veteran"]
    column_chart(s, [c.capitalize() for c in classes], [int(counts.get(c, 0)) for c in classes],
                 457200, 1463040, 6583680, 4754880)
    table(s, [["Type", "Rule"], ["One-off", "1 season"], ["Occasional", "2–3 seasons"],
              ["Recurring", "4 or more seasons, not a veteran"],
              ["Veteran", "10 or more seasons, and present in at least 75% of the seasons between its "
                          "first and last"]], 7498080, 1645920, [1188720, 3047695], size=12)
    last_debut = int(tc.loc[tc["class"] == "veteran", "first"].max())
    text(s, 7498080, 4663440, 4236415, 731520,
         [f"No team that first competed after {last_debut} is a veteran yet — later teams have not "
          "had ten seasons by 2025."], size=13, color=MUTED)
    footer(s, foot)

    # 4 · veterans season by season
    s = blank(prs)
    title(s, f"The {n_vet} veteran teams, season by season")
    text(s, 457200, 1005840, 5455768, 868680, [[
        B("How to read it. "),
        ("One row per veteran team, ordered by its first season (left half continues on the right); one "
         "square per season it took part. A hollow square is a season the team was registered without a "
         "project abstract.", {})]], size=12.5)
    text(s, 6278728, 1005840, 5455768, 868680, [[
        B("Colour: the country's Location Quotient (LQ) "),
        ("— its share of iGEM teams divided by its share of synthetic-biology papers, 2004–2025. ", {}),
        C("Red, LQ > 1: ", RED), ("a larger part of iGEM than of the literature. ", {}),
        C("Blue, LQ < 1: ", BLUE), ("a smaller part.", {})]], size=12.5)
    picture(s, src("team_continuity_veterans_part1.png"), 457200, 1830020, 5501488, 4525060)
    picture(s, src("team_continuity_veterans_part2.png"), 6233008, 1830020, 5501488, 4525060)
    footer(s, foot)

    # 5 · countries with veterans
    s = blank(prs)
    title(s, "Countries with veteran teams",
          "Teams = all of the country's teams over 2004–2025; share = veterans as a share of those teams")
    ct = (tc.groupby("country").agg(teams=("team", "size"),
                                    veterans=("class", lambda x: int((x == "veteran").sum())))
          .query("veterans > 0").sort_values(["veterans", "teams"], ascending=False))
    body = [[COUNTRY_NAME.get(c, c), f"{r.teams:,}", str(r.veterans), f"{r.veterans / r.teams:.0%}"]
            for c, r in ct.iterrows()]
    half = (len(body) + 1) // 2
    widths = [2286000, 1026109, 1026109, 1026110]
    for k, chunk in enumerate([body[:half], body[half:]]):
        if chunk:
            table(s, [["Country", "Teams", "Veterans", "Share"]] + chunk, 457200 + k * 5912968,
                  1508760, widths, row_h=457200, align_right=(1, 2, 3))
    footer(s, foot)

    # 6 · paths on the topic map
    s = blank(prs)
    title(s, "Where the longest-running teams went on the topic map")
    picture(s, src("team_continuity_paths.png"), 457200, 1097280, 7863840, 5285424)
    text(s, 8686800, 1234440, 3047695, 5029200, [
        [B("The 12 teams with the most seasons on the map.")],
        "Grey dots: every iGEM project, 2004–2025, placed by what it is about.",
        "Coloured path: one team's projects in order — light blue early, dark blue late; the open circle "
        "is its first season.",
        "Panel title: the team's “home” topic cluster (where most of its seasons fall) and the share of "
        "seasons spent there.",
        [("Long-running teams do not stay in one area: most move across the map from one season to the "
          "next, with a mild pull back to a home cluster.", {"color": MUTED})],
    ], size=13, space_after=10)
    footer(s, foot)

    # 7 · home cluster stripes
    v = loy.loc["veteran"]
    s = blank(prs)
    title(s, "Home cluster, season by season (veteran teams)")
    text(s, 457200, 1005840, 5455768, 868680, [[
        B("How to read it. "),
        ("One row per veteran team, one square per season with a project on the map. ", {}),
        C("Blue: ", HOME), ("in the team's home cluster (its most frequent, named at the right). ", {}),
        C("Orange: ", AWAY), ("elsewhere. The % is the team's topic loyalty; rows run from most to least "
                              "loyal.", {})]], size=12.5)
    text(s, 6278728, 1005840, 5455768, 868680, [[
        B("Result. "),
        (f"Veteran teams spend on average {v['loyalty']:.0%} of their seasons in their home cluster, "
         f"against {v['null_loyalty']:.0%} expected if each season's topics were shuffled among all "
         f"teams; they visit {v['n_macro']:.1f} of the {int(v['n_macro_total'])} macro clusters on "
         "average.", {})]], size=12.5)
    picture(s, src("team_continuity_topic_stripes_part1.png"), 457200, 1830020, 5501488, 4525060)
    picture(s, src("team_continuity_topic_stripes_part2.png"), 6233008, 1830020, 5501488, 4525060)
    footer(s, foot)

    prs.save(path)
    print(f"Saved → {path}  ({len(prs.slides)} slides)")


# ── deck 2: veteran teams on the country plane (notebook 11) ──────────────────
VIEWS = [  # (table key, title, windows line, how to read)
    ("cumulative", "Cumulative windows", "2004 → 2009 · 2014 · 2019 · 2025",
     "“Where did the team stand as of year Y, counting everything up to then?” The last point is the "
     "snapshot point; the axes are the snapshot's."),
    ("rolling", "Rolling 5-year windows", "stepped one year at a time, 2006–2023",
     "“How did the team move year by year?” Consecutive windows share four of their five years, and a "
     "team has about one season a year, so single steps are noisy."),
    ("blocks", "Non-overlapping blocks", "2004–09 · 2010–14 · 2015–19 · 2020–25",
     "“What did the team do in each era?” Each point uses separate data, so a move is a real change; "
     "a team with no linked season in an era has no point there."),
]


def _fmt_signed(x):
    return f"{x:+.2f}"


def _window_line(t, key, labels):
    """'Linked seasons / university papers' per window for one team (or a summary for rolling)."""
    rows = t.set_index("window")
    if key == "rolling":
        drawn = rows[rows["plotted"]]
        if not len(drawn):
            return "No window with data"
        lo, hi = int(drawn["n_linked"].min()), int(drawn["n_linked"].max())
        return (f"{len(drawn)} of {len(labels)} windows with data   ·   {lo}–{hi} linked seasons "
                "per window")
    parts = []
    for lab in labels:
        if lab in rows.index and rows.at[lab, "plotted"]:
            parts.append(f"{lab}: {int(rows.at[lab, 'n_linked'])} / {int(rows.at[lab, 'papers'])}")
        else:
            parts.append(f"{lab}: —")
    return "   ·   ".join(parts)


def quadrant_deck(path):
    tabs = {k: pd.read_csv(src(f"team_orientation_{k}.tsv"), sep="\t")
            for k in ("snapshot", "blocks", "cumulative", "rolling")}
    labels = {tot.scheme_key(s): s.labels for s in tot.SCHEMES}
    snap = tabs["snapshot"]
    teams = snap[snap["kind"] == "team"]
    drawn = teams[teams["plotted"]]
    countries = list(dict.fromkeys(c for c in tot.COUNTRIES if c in set(snap["iso3"])))
    inst = pd.read_csv(tot.INSTITUTION_FILE, dtype=str, keep_default_na=False)
    tc = pd.read_csv(src("team_continuity.tsv"), sep="\t").set_index("team_key")
    vets = tc[(tc["class"] == tot.TEAM_CLASS) & tc["country"].isin(countries)]
    foot = (f"Run {RUN.date} · 05-reporting/11-team_orientation_trajectory.ipynb · team names and "
            "universities: 00-IGEM_teams_dataset/*.csv (under review)")
    cname = {c: COUNTRY_NAME.get(c, c) for c in countries}
    prose = {c: ("the " if c in ("USA", "GBR", "NLD") else "") + cname[c] for c in countries}

    prs = new_deck()
    # 1 · title, with the three country snapshots
    s = blank(prs, dark=True)
    text(s, LEFT, 640080, WIDTH, 1463040,
         ["Veteran teams on the Location Quotient × precedence-orientation plane"],
         size=36, font=TITLE_FONT, bold=True, color=WHITE)
    text(s, LEFT, 2148840, WIDTH, 731520,
         [f"The veteran teams of {', '.join(prose[c] for c in countries[:-1])} and {prose[countries[-1]]} "
          "on the plane of the country appendix, each with its country's own path as reference"],
         size=16, color=SUBTLE)
    for k, c in enumerate(countries[:3]):
        x = 472288 + k * 3840480
        picture(s, src(f"team_orientation_snapshot_{c}.png"), x, 3200400, 3566160, 2852928)
        text(s, x, 6126480, 3566160, 274320, [f"{cname[c]} — all seasons pooled"], size=11,
             color=SUBTLE, align=PP_ALIGN.CENTER)
    footer(s, foot, dark=True)

    # 2 · how to read
    s = blank(prs)
    title(s, "How to read the charts", size=28)
    text(s, LEFT, 1188720, 5852160, 5029200, [
        [B("Same plane as the country appendix. "),
         ("Teams and their country share the axes of geography_lead_orientation.png and of the country "
          "trajectories.", {})],
        [B("x — Location Quotient (log2), computed inside the time window. "),
         ("For a country: its share of iGEM teams divided by its share of the synthetic-biology papers. "
          "For a team: its share of iGEM teams divided by its university's share of the papers. The "
          "iGEM share has the same denominator for both, so teams and countries are on one scale.", {})],
        [B("y — precedence orientation. "),
         ("The mean, over the overlap-zone topics a team's seasons sit near, of the gap in years between "
          "when iGEM teams and when the literature first reached each topic. Below the line = topics iGEM "
          "reached first; above = topics the literature reached first.", {})],
        [B("Paths. "),
         ("The dark path with square markers is the country; thin paths are its veteran teams. An open "
          "circle marks a team's first window with data, arrows run forward in time, the name sits at the "
          "latest point.", {})],
        [B("Colour. "), ("A team's university LQ over all seasons: ", {}), C("red > 1", RED),
         (", ", {}), C("blue < 1", BLUE), (".", {})],
        [B("Who. "),
         ("Veterans from the team-level analysis: ≥ 10 seasons and present in ≥ 75% of the seasons "
          "between the first and the last, with renamed teams merged.", {})],
    ], size=12.5, space_after=9)
    picture(s, src("team_orientation_snapshot_all.png"), 6675120, 1188720, 5059375, 4047500)
    text(s, 6675120, 5327660, 5059375, 457200,
         ["All three countries and their veteran teams, all seasons pooled (team_orientation_snapshot_all.png)"],
         size=10, color=MUTED)
    footer(s, foot)

    # 3 · matching teams to universities
    s = blank(prs)
    title(s, "Matching each team to its university", size=28)
    missing = vets.index.difference(drawn["entity"])
    no_inst = [t for t in missing if t in set(inst.loc[inst["openalex_institutions"] == "", "name_identity"])]
    no_link = [t for t in missing if t not in no_inst]
    n_single = int(((inst["openalex_institutions"] != "")
                    & ~inst["openalex_institutions"].str.contains(";")).sum())
    text(s, LEFT, 1188720, 5394960, 5029200, [
        [B("Paper side of the team LQ. "),
         ("Papers published in the window that list any of the team's universities (OpenAlex institution "
          "names), divided by all paper–institution counts in the window — the institution version of the "
          "country count (one per distinct country on a paper).", {})],
        [B("A hand-checked table. "),
         (f"team_openalex_institutions.csv links each of the {len(inst)} veteran teams to its OpenAlex "
          f"institution(s); {n_single} map to one institution. University hospitals are left out. The "
          "table is being checked by collaborators.", {})],
        [B("Two teams of one university "),
         ("(e.g. Tsinghua and Tsinghua-A) share the paper side but each has its own iGEM share.", {})],
        [B(f"Drawn: {len(drawn)} of {len(vets)} veteran teams. "),
         (f"No university with papers in the corpus: {', '.join(no_inst) or 'none'}. "
          f"No season near an overlap topic: {', '.join(no_link) or 'none'}.", {})],
    ], size=13, space_after=10)
    special = inst[(inst["openalex_institutions"] == "") | inst["openalex_institutions"].str.contains(";")
                   | inst["name_identity"].isin(["Evry-Paris-Saclay"])]
    rows = [["Team", "OpenAlex institution(s)"]] + [
        [r.name_identity, r.openalex_institutions.replace("; ", " · ") or "— (none in the corpus)"]
        for r in special.itertuples()]
    text(s, 6309360, 1188720, 5425135, 320040, [[B("Teams that are not a simple one-to-one match")]], size=13)
    table(s, rows, 6309360, 1600200, [1737360, 3687775], row_h=420000, size=10.5)
    footer(s, foot)

    # 4 · what the points rest on
    s = blank(prs)
    title(s, "What each team point rests on", size=28)
    cov = []
    for key in ("snapshot", "blocks", "cumulative"):
        t = tabs[key][tabs[key]["kind"] == "team"]
        for (ws, win), g in t.groupby(["window_start", "window"]):
            d = g[g["plotted"]]
            cov.append([key if key != "blocks" else "blocks", win, str(len(g)), str(len(d)),
                        f"{d['n_linked'].median():.1f}" if len(d) else "—",
                        f"{d['papers'].median():.0f}" if len(d) else "—"])
    table(s, [["View", "Window", "Teams active", "Drawn", "Median linked seasons", "Median univ. papers"]]
          + cov, LEFT, 1188720, [1371600, 1005840, 1051560, 777240, 1325880, 1325880],
          row_h=380000, size=10.5, margin=54864, align_right=(2, 3, 4, 5))
    extreme = drawn.sort_values("papers").iloc[0]
    text(s, 7498080, 1188720, 4236415, 5029200, [
        [B("Few linked seasons. "),
         ("A team takes part about once a year, and only some seasons sit near an overlap topic. Most "
          "team points rest on one to three linked seasons per window, so a single season can move a "
          "point by several years.", {})],
        [B("Small universities, extreme x. "),
         (f"A university with few papers gives a large LQ: {extreme['entity']} has "
          f"{int(extreme['papers'])} paper(s) in the corpus and sits at log2 LQ "
          f"{_fmt_signed(extreme['log2_lq'])}.", {})],
        [B("Most veterans sit right of zero. "),
         (f"{int((drawn['log2_lq'] > 0).sum())} of {len(drawn)} drawn teams have a university LQ above 1: "
          "ten or more iGEM seasons is a large iGEM presence next to most universities' paper output.", {})],
        [("The single-team pages at the end print the linked seasons and university papers behind each "
          "point.", {"color": MUTED})],
    ], size=13, space_after=10)
    footer(s, foot)

    # 5 · all three countries, snapshot
    s = blank(prs)
    title(s, "All three countries and their veteran teams — all seasons pooled", size=28)
    picture(s, src("team_orientation_snapshot_all.png"), LEFT, 1097280, 6583680, 5266944)
    summ = [["Country", "Teams drawn", "Univ. LQ > 1", "Country y", "Median team y"]]
    for c in countries:
        d = drawn[drawn["iso3"] == c]
        cy = snap[(snap["kind"] == "country") & (snap["iso3"] == c)]["orientation"].iloc[0]
        summ.append([cname[c], str(len(d)), str(int((d["log2_lq"] > 0).sum())),
                     _fmt_signed(cy), _fmt_signed(d["orientation"].median())])
    text(s, 7315200, 1188720, 4419295, 320040, [[B("The countries and their veterans")]], size=13)
    table(s, summ, 7315200, 1600200, [1188720, 777240, 822960, 777240, 853135], row_h=420000,
          size=10.5, margin=54864, align_right=(1, 2, 3, 4))
    text(s, 7315200, 3474720, 4419295, 2651760, [
        "y = precedence orientation in years; below zero = topics iGEM reached first.",
        "Large dark markers are the countries (circle China, triangle USA, square France); small markers "
        "are their veteran teams, coloured by university LQ.",
    ], size=12, color=MUTED, space_after=8)
    footer(s, foot)

    # 6 · per country: snapshot + three views
    for c in countries:
        d = drawn[drawn["iso3"] == c].sort_values("log2_lq", ascending=False)
        s = blank(prs)
        title(s, f"{cname[c]} — {len(d)} veteran teams, all seasons pooled", size=28,
              sub=f"{len(vets[vets['country'] == c])} veteran teams in {cname[c]}; teams ordered by "
                  "university Location Quotient, largest first")
        picture(s, src(f"team_orientation_snapshot_{c}.png"), LEFT, 1371600, 6217920, 4974336)
        body = [[r.entity, _fmt_signed(r.log2_lq), _fmt_signed(r.orientation), str(int(r.n_linked))]
                for r in d.itertuples()]
        half = (len(body) + 1) // 2
        chunks = [body[:half], body[half:]] if len(body) > 16 else [body]
        row_h = min(300000, int(4.95 * IN / (max(len(ch) for ch in chunks) + 1)))
        widths = [1170000, 470000, 470000, 400000] if len(chunks) == 2 else [2011680, 731520, 731520, 731520]
        for k, ch in enumerate(chunks):
            table(s, [["Team", "log2 LQ", "y", "linked"] if len(chunks) == 2 else
                      ["Team", "log2 LQ", "orientation", "linked seasons"]] + ch,
                  6858000 + k * 2468880, 1371600, widths, row_h=row_h,
                  size=8 if len(chunks) == 2 else 10.5, margin=27432, align_right=(1, 2, 3))
        footer(s, foot)

        for key, name, windows, how in VIEWS:
            s = blank(prs)
            title(s, f"{cname[c]} — {name.lower()}", size=28, sub=windows)
            picture(s, src(f"team_orientation_{key}_{c}.png"), LEFT, 1371600, 6217920, 4974336)
            t = tabs[key]
            tt = t[(t["kind"] == "team") & (t["iso3"] == c)]
            per = []
            for (ws, win), g in tt.groupby(["window_start", "window"]):
                dd = g[g["plotted"]]
                per.append(f"{win}: {len(dd)} of {len(g)} teams"
                           + (f" · median {dd['n_linked'].median():.0f} linked" if len(dd) else ""))
            if key == "rolling":
                drawn_counts = tt.groupby("window")["plotted"].sum()
                per = [f"{int(drawn_counts.min())}–{int(drawn_counts.max())} teams drawn per window "
                       f"(of {tt['entity'].nunique()} active over the period)"]
            text(s, 6949440, 1371600, 4785055, 4846320, [
                [B("How to read it. "), (how, {})],
                [B("Teams drawn per window. ")],
                *[[(p, {"color": MUTED})] for p in per],
                [("Single-team pages at the end show each path on its own.", {"color": MUTED})],
            ], size=12.5, space_after=7)
            footer(s, foot)

    # 7 · single-team pages
    s = blank(prs)
    title(s, "Single-team pages", size=28)
    text(s, LEFT, 1188720, WIDTH, 2286000, [
        "One page per drawn veteran team, with its country's path for reference, in the three time views. "
        "Under each chart: linked seasons / university papers per window (— = no point in that window).",
        f"Ordered by country ({', '.join(cname[c] for c in countries)}), then by university Location "
        "Quotient, largest first.",
    ], size=14, space_after=10)
    footer(s, foot)
    for c in countries:
        for r in drawn[drawn["iso3"] == c].sort_values("log2_lq", ascending=False).itertuples():
            s = blank(prs)
            marker(s, 457200, 484632, RED if r.log2_lq > 0 else BLUE)
            info = tc.loc[r.entity] if r.entity in tc.index else None
            universities = inst.loc[inst["name_identity"] == r.entity, "openalex_institutions"]
            title(s, f"{r.entity} ({cname[c]})", size=28, x=914400, w=10820095)
            sub = (f"{int(info['n_seasons'])} seasons ({int(info['first'])}–{int(info['last'])}) · "
                   if info is not None else "")
            sub += (f"university LQ {r.lq:.2f} (log2 {_fmt_signed(r.log2_lq)}) · orientation "
                    f"{_fmt_signed(r.orientation)} from {int(r.n_linked)} linked seasons · OpenAlex: "
                    f"{universities.iloc[0].replace('; ', ' · ') if len(universities) else '—'}")
            text(s, 914400, 932688, 10820095, 420000, [sub], size=11.5, color=MUTED)
            t_all = {k: tabs[k][(tabs[k]["kind"] == "team") & (tabs[k]["entity"] == r.entity)]
                     for k, *_ in VIEWS}
            for k, (key, name, windows, _) in enumerate(VIEWS):
                x = 457200 + k * 3820058
                text(s, x, 1645920, 3637178, 274320, [[B(name)]], size=13)
                text(s, x, 1920240, 3637178, 256032, [windows], size=10, color=MUTED)
                png = src(f"team_orientation_{key}_by_team/{c}_{tot._safe(r.entity)}.png")
                picture(s, png, x, 2286000, 3637178, 2909743)
                head = "Linked seasons per window" if key == "rolling" else "Linked seasons / univ. papers"
                text(s, x, 5305471, 3637178, 457200,
                     [[B(head + " | ", color=MUTED, size=10),
                       (_window_line(t_all[key], key, labels[key]), {"color": MUTED, "size": 10})]], size=10)
            text(s, 457200, 6172200, 11277295, 256032,
                 [f"Teams ordered by country, then by university Location Quotient, largest first. Colour "
                  f"square: university LQ over all seasons (red > 1, blue < 1)."], size=9, color=MUTED)
            footer(s, foot)

    prs.save(path)
    print(f"Saved → {path}  ({len(prs.slides)} slides)")


def main():
    global RUN
    RUN = open_run("06")
    tot.RUN = RUN
    team_level_deck(RUN.out("team_level_analysis.pptx"))
    quadrant_deck(RUN.out("team_level_analysis_quadrants.pptx"))


if __name__ == "__main__":
    main()
