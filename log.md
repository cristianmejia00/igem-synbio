# Project log

Newest entry first. Each entry records what changed, where the results are, and what is
still open.

---

## 2026-12-18 — Regressions, part A: does iGEM come before the literature in a topic?

### Where the results are now

| Folder | What it holds | Status |
| --- | --- | --- |
| `assets/2026-12-18/05/` | `regression_topic_*` (panel, Granger table, event study, trend break, figure) | **Latest** |
| `assets/2026-12-18/00`–`05` | Copies of the upstream files the script reads | Unchanged copies |

Country results are still in `2026-09-21`; team results in `2026-11-10`.

### What we did

**1. Planned the regression programme.** The question is how iGEM affects synbio
publishing: through *direction* (the literature moves toward topics where teams worked
first) and through *volume* (more papers from places that run teams). We start with
design A, a topic × year panel, which tests direction with the data we already have.
Volume needs institutions matched to OpenAlex (design B) or a country × topic × year panel.

**2. New script `05-reporting/regression_topic_panel.py`** and estimator
`05-reporting/aux/regression.py` (PPML with high-dimensional fixed effects and
cluster-robust SEs). The estimator gives the same coefficients as statsmodels'
Poisson GLM with dummy columns (`--check`). The panel has 225 paper topics × 2004–2025.
Teams are linked to topics by two rules: the precedence table's **map** neighbourhood,
applied to all topics, and the nearest topic in **embedding** space. Topic and year fixed
effects throughout; SEs clustered by topic.

### Results as of today

Coefficients are on log(1 + teams or papers in a 3-year window). Map / embedding rule.

- **Past teams predict a topic's papers** (G1): +0.29 / +0.36 (SE ≈ 0.04).
- **But future teams predict them as well** (G2 placebo lead): lag +0.16 / +0.24, lead
  +0.15 / +0.15; lag − lead +0.01 / +0.09, not significant. Teams and papers rise
  together within a topic.
- **Teams line up with the topic's future literature, not its past** (R2): this year's
  teams are predicted by papers of the next 3 years (+0.16 / +0.34), not by papers of the
  past 3 years (−0.07 / −0.07); lag − lead −0.23 / −0.40, p < 0.01. This is the
  precedence result in regression form.
- **With topic-specific linear trends** (G4, R4) the map rule shows nothing. The
  embedding rule keeps past teams → papers (+0.092, SE 0.042; lag − lead +0.124, SE 0.046)
  and weakly the reverse asymmetry (p ≈ 0.07).
- **Event study:** papers are already rising before a topic's first or third team
  arrives, and keep rising after. In the stacked design the pre-arrival slope is +0.02 to
  +0.07 a year (significant for the third team). There is **no significant change in
  slope** (−0.04 to +0.05) **or jump** at arrival under any rule.
- **Reading:** iGEM teams arrive early in topics that are on the rise. They are a leading
  indicator of where the literature goes. At the topic level, the data don't show that the
  teams make the literature grow faster.

### Cautions

- Topics are clusters of papers that exist by 2025, so every topic is one the literature
  took up. A team area that never became literature is not in the panel. This favours
  "teams precede growth".
- The map rule is noisy: one stray team can set a topic's "first arrival". The embedding
  rule gives every team exactly one topic.
- The stacked design uses arrival cohorts 2009–2019 only (it needs 5 years before and 6
  after). The 2005–08 arrivals are only in the TWFE event study.
- A third of papers are topic −1 outliers. Reassigning them to the nearest topic (B1)
  doesn't change the results.
- Run with `IGEM_ALLOW_STALE=1` (the false consistency warning, as before).

### Open items

- [ ] Design A2: country × topic × year (country×year, topic×year and country×topic fixed
      effects). It tests whether a country's own teams in topic k come before that
      country's papers in k: volume *from places* and direction together.
- [ ] Design B/C: institution-level staggered DiD. Needs iGEM institutions (~2,850
      strings) matched to OpenAlex/ROR and yearly total output per institution.
- [ ] Optional: a topic-level hazard model for "time to literature take-off", and
      HonestDiD-style bounds on the event study given the pre-trend.
- [ ] Nothing from today is committed yet.

### How to rebuild today's results

```bash
cd 05-reporting
IGEM_ALLOW_STALE=1 python regression_topic_panel.py --check
```

---

## 2026-11-10 — Team identities, veteran teams on the country plane, new team decks

### Where the results are now

The newest results are split across two run folders:

| Folder | What it holds | Status |
| --- | --- | --- |
| `assets/2026-11-10/05/` | Team-level results: `team_continuity*` (notebook 10) and `team_orientation*` (notebook 11) | **Latest**, built with the new team-name table |
| `assets/2026-11-10/06/` | `team_level_analysis.pptx` (7 slides) and `team_level_analysis_quadrants.pptx` (71 slides) | **Latest** |
| `assets/2026-11-10/00`–`04`, and 4 files in `05/` | Copies of the upstream files these notebooks read (topic models, names, joint map, LQ table, precedence table) | Unchanged copies, not re-computed |
| `assets/2026-09-21/05/` | Country-level results: geography LQ, topic matrix, **country trajectories** (`geography_orientation_trajectory*`), outsiderness, precedence, maps | Still current; not re-run today |
| `assets/2026-09-21/06/` | `trajectories_appendix.pptx`, `trajectories_v2.pptx`, the two `.md` notes, the Excel workbooks | Still current |
| `assets/2026-09-21/06/archive/` | The old `team_level_analysis.pptx` (13 Oct), the two `.html` pages and their `_files/` folders | Superseded |
| `archive/2026-09-21_actual/` | An unfinished re-download of the OpenAlex papers (21 Sep), never used by any result | Archived |

So the **country trajectories still live in `2026-09-21`** and the **team analyses in
`2026-11-10`**. Nothing about the countries changed today: the topic model, the joint map
and the country LQ / orientation values are the same files in both folders.

### What we did

**1. Clarified the two September run folders.** `2026-09-21` is the complete run. The
papers dataset there is the March 2026 OpenAlex download, which matches the paper topic
model (19,017 papers). `2026-09-21_actual` held a fresh download from 21 Sep: about 4,500
papers that are not in the March set, and missing the `referenced_works` column, which made the
merge notebook fail. The pipeline never read that folder (its name doesn't match
`YYYY-MM-DD`). It has been moved to `archive/`.

**2. Team identities: one team, many names.** Notebook 10 used to treat two names as one
team only when they differed in spelling, so renamed teams were split. Paris-Bettencourt
was four teams: `Paris` (2007–09), `Paris_Liliane_Bettencourt` (2010),
`Paris_Bettencourt` (2011–22) and `Paris-Bettencourt` (2023). We created
`00-IGEM_teams_dataset/team_name_identity.csv`: 1,357 registered names mapped to 1,120
teams (`id`, `name_variant`, `name_identity`, `country`).

- A name is matched together with its country, because `UGA` is two different teams:
  University of Georgia (USA) and Université Grenoble Alpes (France).
- The table includes the spelling merges for every country, plus proposed renames for
  France: Paris-Bettencourt, Evry-Paris-Saclay, Sorbonne University (incl. UPMC),
  Toulouse-INSA-UT, Grenoble-Alpes, INSA-Lyon and LYON.
- Read by `05-reporting/aux/teams.py`. Names missing from the table count as their own
  team, with a warning.

**3. iGEM HQ placeholder teams.** `Example`, `Example_2`, `Example_CL` and
`Registry_Example` (19 team-seasons) are removed from the team analyses. The list now
lives in `aux/teams.py`. **Decision:** they stay in `igem.txt`, and so in the topic model
and the country analyses. Removing them there would mean re-running 02 → 06; for now they
are ignored in the results.

**4. Notebook 10 (`10-team_continuity.ipynb`) updated and re-run.**

- Teams are identified by `name_identity`. `team_continuity.tsv` gains a `name_variants`
  column.
- New outputs:
  - the veterans and topic-stripes charts in two halves, for the slides;
  - `team_continuity_loyalty.tsv`.

**5. New notebook 11 (`11-team_orientation_trajectory.ipynb`).** It places the veteran
teams of China, the USA and France on the plane of the country appendix, Location Quotient ×
precedence orientation, with each country's own path drawn as the reference. The code is in
`05-reporting/team_orientation_trajectory.py`, which reuses the country script's links,
time windows and figure style.

- **x = university Location Quotient:** the team's share of iGEM teams in the window
  divided by its university's share of the papers in the window. The iGEM denominator is
  the same one the country LQ uses.
- **y:** the mean Δq1 of the team's own linked topics.
- **Time views:** the snapshot (2004–25), blocks, cumulative windows and rolling windows.
- The university of each team is set by hand in
  `00-IGEM_teams_dataset/team_openalex_institutions.csv` (57 rows, OpenAlex institution
  names).

**6. New decks and a script to rebuild them.** `06-deliverables/team_slides.py` builds
both decks from the TSVs and PNGs, so every number on the slides comes from the data.
Run it after notebooks 10 and 11.

- `team_level_analysis.pptx`: same 7-slide structure as the October deck, with new
  numbers. The red note "renamed teams count as two" is replaced by the identity table.
- `team_level_analysis_quadrants.pptx`:
  - how to read the charts and how teams were matched to universities;
  - how many seasons and papers sit behind each point;
  - all three countries together;
  - for each country, the snapshot plus three time views;
  - one page per team (53 teams).

**7. Cleanup of `assets/2026-09-21/06/`:** see the table above.

### Results as of today

- **Teams:** 3,885 team-seasons; 3,804 of them have an abstract and a place on the map.
  190 teams appear under more than one name.
- **Classes:** 552 one-off, 226 occasional, 247 recurring, **95 veterans** (before: 564 /
  230 / 249 / 92, out of 1,135 teams).
- **Veterans by country:** China 30, USA 21, Germany 7, Canada 6, **France 6** (was 3).
  Evry-Paris-Saclay, Toulouse-INSA-UT and Sorbonne University now qualify, alongside
  Paris-Bettencourt, Aix-Marseille and Ionis-Paris.
- **Paris-Bettencourt:** 16 seasons, 2007–2023, the oldest French team.
- **Topic loyalty:** veterans spend 41% of their seasons in their home cluster, against 34%
  if topics were shuffled, and visit 5.3 of the 10 macro clusters.
- **Veteran teams on the plane:** 53 of 57 are drawn.
  - Not drawn: Ionis-Paris, Gaston_Day_School and WLC-Milwaukee have no university with
    papers in the corpus; Sorbonne University has no season near an overlap topic.
  - 48 of the 53 have a university LQ above 1. Only MIT, Minnesota, the two SJTU teams and
    Tsinghua-A sit left of zero.
  - Country snapshot points (log2 LQ, orientation): China (+0.79, −1.03), USA (−0.29, −1.29),
    France (+0.25, +0.16).

### Cautions

- **Team y values are thin:** a median of 4 linked seasons per team in the snapshot, and
  1–2 per window in the time views. Rolling windows are especially noisy.
- **Universities with very few papers give extreme x values:** XJTLU-CHINA has 1 paper and
  lands at log2 LQ +6.7.
- **False consistency warning:** the consistency check flags the papers files, because
  `synbio_openalex.txt` was re-merged on 21 Sep with the same papers and no older copy is
  kept to compare against. Notebooks 10 and 11 were run with `IGEM_ALLOW_STALE=1`.

### Open items

- [ ] Collaborators review `team_name_identity.csv`. Start with France (ids 575–624), then
      the other countries, where only spelling variants are merged so far.
- [ ] Collaborators review `team_openalex_institutions.csv`. Judgement calls:
      Paris-Bettencourt (CRI + Université Paris Cité), Toulouse (three institutions),
      Evry (Université d'Évry only, not Paris-Saclay), Michigan (two OpenAlex entries).
- [ ] After the reviews, re-run notebooks 10 and 11, then `python 06-deliverables/team_slides.py`.
- [ ] Consider a minimum number of university papers before a team is drawn, like the
      "≥ 10 teams" rule for countries.
- [ ] Nine teams have a one-season country error in the source data (e.g. Cambridge 2006
      listed as USA). Fix at the source, or note it.
- [ ] Optional: re-run the country trajectories (`08-appendix.ipynb`) into a new run folder
      so that countries and teams sit in one folder.
- [ ] Optional: fix the false consistency warning.
- [ ] Nothing from today is committed yet.

### How to rebuild today's results

```bash
cd 05-reporting
IGEM_ALLOW_STALE=1 jupyter nbconvert --to notebook --execute --inplace 10-team_continuity.ipynb
IGEM_ALLOW_STALE=1 jupyter nbconvert --to notebook --execute --inplace 11-team_orientation_trajectory.ipynb
cd ..
IGEM_ALLOW_STALE=1 python 06-deliverables/team_slides.py
```
