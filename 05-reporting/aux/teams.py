"""Team identities: which registered iGEM team names belong to the same team.

iGEM registers a team anew every season, and a returning team can change its name
(``Paris`` → ``Paris_Bettencourt``) or its spelling (``BGU-Israel`` / ``BGU_ISRAEL``).
``00-IGEM_teams_dataset/team_name_identity.csv`` is a hand-checked table that maps every
registered name to one team identity:

    id             row number (for finding a row quickly; not used by the code)
    name_variant   the team name as registered with iGEM
    name_identity  the team it belongs to (several variants share one identity)
    country        the country registered with that name

A name is looked up together with its country, because one name can belong to two
teams (``UGA`` is the University of Georgia in the USA and Université Grenoble Alpes
in France). A name the table does not list yet keeps its own name as identity, with a
printed warning, so new seasons work before the table is updated.
"""
import pandas as pd

from .paths import PROJECT_ROOT

IDENTITY_FILE = PROJECT_ROOT / "00-IGEM_teams_dataset" / "team_name_identity.csv"
COLUMNS = ["id", "name_variant", "name_identity", "country"]

# iGEM HQ demo/test registrations, not competing teams. They are not in the identity
# table and are removed from the team-level analyses.
PLACEHOLDER_TEAMS = ["Example", "Example_2", "Example_CL", "Registry_Example"]


def _norm(names: pd.Series) -> pd.Series:
    return names.astype(str).str.lower().str.replace(r"[^a-z0-9]", "", regex=True)


def is_placeholder(names: pd.Series) -> pd.Series:
    """True for iGEM HQ placeholder registrations (any spelling of PLACEHOLDER_TEAMS)."""
    return _norm(names).isin(set(_norm(pd.Series(PLACEHOLDER_TEAMS))))


def load_identity_table(path=IDENTITY_FILE) -> pd.DataFrame:
    """Read and check the identity table."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = set(COLUMNS) - set(table.columns)
    if missing:
        raise ValueError(f"{path.name} is missing column(s) {sorted(missing)}")
    for col in COLUMNS:
        table[col] = table[col].str.strip()
    # An empty identity means the name is its own team.
    table["name_identity"] = table["name_identity"].where(
        table["name_identity"] != "", table["name_variant"])
    dup = table[table.duplicated(["name_variant", "country"], keep=False)]
    if len(dup):
        raise ValueError(f"{path.name} lists the same name and country more than once:\n"
                         + dup.to_string(index=False))
    return table


def team_identity(names: pd.Series, countries: pd.Series, path=IDENTITY_FILE) -> pd.Series:
    """The team identity of each (name, country) pair, from the identity table."""
    table = load_identity_table(path)
    lookup = dict(zip(zip(table["name_variant"], table["country"]), table["name_identity"]))
    pairs = list(zip(names.astype(str).str.strip(), countries.astype(str).str.strip()))
    identity = pd.Series([lookup.get(p) for p in pairs], index=names.index, dtype=object)

    unlisted = sorted({p for p, i in zip(pairs, identity) if i is None})
    if unlisted:
        print(f"⚠ {len(unlisted)} team name(s) not in {path.name}; each is kept as its own "
              f"team. Add them to the table:")
        for name, country in unlisted:
            print(f"    {name},{country}")
    return identity.fillna(names.astype(str).str.strip())
