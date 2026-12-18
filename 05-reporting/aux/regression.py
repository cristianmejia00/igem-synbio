"""Poisson pseudo-maximum likelihood (PPML) with high-dimensional fixed effects.

A small, dependency-free implementation of the estimator in Correia, Guimarães & Zylkin
(2020, *Stata Journal* 20(1), "Fast Poisson estimation with high-dimensional fixed
effects"), the method behind Stata's ``ppmlhdfe`` and R's ``fixest::fepois``:

- iteratively re-weighted least squares on the Poisson working variable;
- at each step the fixed effects are partialled out of the working variable and the
  regressors by weighted alternating projections (Frisch–Waugh–Lovell), so a fixed
  effect with thousands of levels never becomes a dummy column;
- observations in a fixed-effect group whose outcome is zero throughout are dropped
  first (they carry no information and would push that group's effect to -inf);
- standard errors are cluster-robust (sandwich on the partialled-out regressors, with
  the G / (G - 1) small-sample factor that ``fixest`` and ``ppmlhdfe`` use).

A fixed effect can also carry its own linear slope (``slopes``): the group's intercept
and its trend in a numeric variable are partialled out together, which is how
topic-specific linear time trends enter.

Used by ``regression_topic_panel.py``. Checked against statsmodels' Poisson GLM with
dummy columns (same coefficients; see that script's ``--check`` option).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class PPMLResult:
    coef: pd.Series
    se: pd.Series
    vcov: pd.DataFrame
    n_obs: int
    n_dropped: int
    n_clusters: int
    iterations: int
    converged: bool

    def contrast(self, a: str, b: str) -> dict:
        """coef_a - coef_b with its standard error, z and p."""
        est = self.coef[a] - self.coef[b]
        se = float(np.sqrt(self.vcov.at[a, a] + self.vcov.at[b, b] - 2 * self.vcov.at[a, b]))
        z = est / se
        return {"coef": est, "se": se, "z": z, "p": 2 * stats.norm.sf(abs(z)),
                "ci_lo": est - 1.96 * se, "ci_hi": est + 1.96 * se}

    def table(self) -> pd.DataFrame:
        z = self.coef / self.se
        return pd.DataFrame({
            "coef": self.coef, "se": self.se, "z": z,
            "p": 2 * stats.norm.sf(np.abs(z)),
            "ci_lo": self.coef - 1.96 * self.se, "ci_hi": self.coef + 1.96 * self.se,
        })


def _codes(s: pd.Series) -> np.ndarray:
    return pd.factorize(s, sort=False)[0]


def _drop_separated(df, y, fe_cols):
    """Drop rows of fixed-effect groups whose outcome is 0 throughout (iterate to a fixed point)."""
    keep = np.ones(len(df), dtype=bool)
    while True:
        changed = False
        for c in fe_cols:
            tot = df.loc[keep].groupby(c, sort=False)[y].transform("sum")
            bad = tot.index[tot.to_numpy() <= 0]
            if len(bad):
                keep[df.index.get_indexer(bad)] = False
                changed = True
        if not changed:
            return keep


def _demean(M, fe, slopes, w, tol=1e-11, maxit=10_000):
    """Partial the fixed effects out of every column of ``M`` (weighted alternating projections).

    ``fe``     list of integer code arrays (plain fixed effects)
    ``slopes`` list of (codes, s) pairs: per-group intercept + slope in s
    """
    M = M.copy()
    plain = [(g, np.bincount(g, weights=w)) for g in fe]
    sloped = []
    for g, s in slopes:
        sw = np.bincount(g, weights=w)
        sbar = np.bincount(g, weights=w * s) / sw
        sc = s - sbar[g]
        sloped.append((g, sw, sc, np.bincount(g, weights=w * sc * sc)))
    for _ in range(maxit):
        delta = 0.0
        for g, sw in plain:
            for j in range(M.shape[1]):
                m = np.bincount(g, weights=w * M[:, j]) / sw
                M[:, j] -= m[g]
                delta = max(delta, np.abs(m).max())
        for g, sw, sc, ss in sloped:
            for j in range(M.shape[1]):
                a = np.bincount(g, weights=w * M[:, j]) / sw
                b = np.divide(np.bincount(g, weights=w * sc * M[:, j]), ss,
                              out=np.zeros_like(ss), where=ss > 0)
                fit = a[g] + b[g] * sc
                M[:, j] -= fit
                delta = max(delta, np.abs(fit).max())
        if delta < tol:
            break
    return M


def ppml_hdfe(df, y, xs, fe, cluster, slopes=None, tol=1e-9, maxit=200):
    """Fit E[y] = exp(X b + fixed effects) by PPML.

    ``df``      data frame; ``y`` outcome column (counts, >= 0); ``xs`` regressor columns
    ``fe``      fixed-effect columns (any hashable values)
    ``slopes``  list of (fe column, numeric column): that group's own linear trend
    ``cluster`` column defining clusters for the standard errors
    """
    slopes = slopes or []
    fe_all = list(dict.fromkeys(list(fe) + [g for g, _ in slopes]))
    d = df.reset_index(drop=True)
    keep = _drop_separated(d, y, fe_all)
    n_dropped = int((~keep).sum())
    d = d.loc[keep].reset_index(drop=True)

    yv = d[y].to_numpy(dtype=float)
    X = d[xs].to_numpy(dtype=float)
    fe_codes = [_codes(d[c]) for c in fe if c not in {g for g, _ in slopes}]
    slope_codes = [(_codes(d[g]), d[s].to_numpy(dtype=float)) for g, s in slopes]

    mu = (yv + yv.mean()) / 2.0
    eta = np.log(mu)
    dev_old, converged, it = np.inf, False, 0
    for it in range(1, maxit + 1):
        z = eta + (yv - mu) / mu
        w = mu
        Zt = _demean(np.column_stack([z, X]), fe_codes, slope_codes, w)
        zt, Xt = Zt[:, 0], Zt[:, 1:]
        XtW = Xt.T * w
        beta = np.linalg.solve(XtW @ Xt, XtW @ zt)
        eta = z - (zt - Xt @ beta)
        mu = np.exp(eta)
        with np.errstate(divide="ignore", invalid="ignore"):
            dev = 2 * np.sum(np.where(yv > 0, yv * np.log(yv / mu), 0.0) - (yv - mu))
        if abs(dev - dev_old) / max(abs(dev), 0.1) < tol:
            converged = True
            break
        dev_old = dev

    # Sandwich on the partialled-out regressors at the final weights.
    Xt = _demean(X, fe_codes, slope_codes, mu)
    bread = np.linalg.inv((Xt.T * mu) @ Xt)
    score = Xt * (yv - mu)[:, None]
    g = _codes(d[cluster])
    G = g.max() + 1
    S = np.zeros((G, X.shape[1]))
    np.add.at(S, g, score)
    V = bread @ (S.T @ S) @ bread * G / (G - 1)
    return PPMLResult(coef=pd.Series(beta, index=xs), se=pd.Series(np.sqrt(np.diag(V)), index=xs),
                      vcov=pd.DataFrame(V, index=xs, columns=xs),
                      n_obs=len(d), n_dropped=n_dropped, n_clusters=int(G),
                      iterations=it, converged=converged)
