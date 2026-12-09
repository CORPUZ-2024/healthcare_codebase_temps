"""
Provider benchmarking: who is really better or worse, after case mix and chance?

    risk_model -> oe_table (indirect standardization) -> funnel_limits -> eb_shrink_oe   (STANDARD)
        vs  mixed_logistic_ratios (random-intercept logistic, predicted / expected)      (ALTERNATIVE)
    risk_model (expected)  (STANDARD)  vs  expected_by_strata (cell rates, no model)  (ALTERNATIVE)
    funnel_flags (Poisson limits)  (STANDARD)  vs  funnel_flags_overdispersed (Spiegelhalter)  (ALTERNATIVE)
    crude_rates (Clopper-Pearson)  (STANDARD)  vs  eb_beta_binomial (unadjusted rates, shrunk)  (ALTERNATIVE)
    + benchmark_percentile, funnel_plot

Three sources of apparent differences between providers: case mix (who they treat), chance
(how many they treat) and quality. Risk adjustment removes the first; funnel limits and shrinkage
deal with the second; what is left is the signal.
"""
from __future__ import annotations

import re as re_
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

RISK_COVARIATES = ["age", "comorbidity_cnt", "prior_admit_flag"]

# ---------------------------------------------------------------------------
# 1. Risk model and O/E (STANDARD)
# ---------------------------------------------------------------------------

def risk_model(patients: pd.DataFrame, covariates: list[str] = RISK_COVARIATES, y: str = "readmit_flag") -> tuple[pd.Series, dict]:
    """Patient-level logistic model WITHOUT provider terms -> expected probability for each patient.

    Returns (expected probability Series, dict with c_statistic and calibration O/E overall).
    The model deliberately ignores the provider: E = what this patient would experience at an
    average provider.
    """
    # Patient-level logistic model on case-mix covariates only (no provider term).
    fit = smf.glm(f"{y} ~ " + " + ".join(covariates), data=patients, family=sm.families.Binomial()).fit()
    # Expected probability for each patient at an average provider.
    p = fit.predict(patients)
    yv = patients[y].to_numpy()
    # Rank predictions to compute the c-statistic (AUC) via the Mann-Whitney formula.
    order = np.argsort(p.to_numpy())
    ranks = np.empty(len(p))
    ranks[order] = np.arange(1, len(p) + 1)
    n1 = yv.sum()
    c = (ranks[yv == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(yv) - n1))    # Mann-Whitney AUC
    return p, {"c_statistic": float(c), "overall_oe": float(yv.sum() / p.sum())}


def expected_by_strata(patients: pd.DataFrame, y: str = "readmit_flag", strata: dict | None = None) -> tuple[pd.Series, dict]:
    """ALTERNATIVE to risk_model: expected events by classic indirect standardization on strata (cells).

    Each patient's expected probability = the event rate of ALL patients in the same cell (e.g. age
    band x comorbidity count x prior admission). No model: this is how SMRs and many state hospital
    reports are built.

    Trade-off
    ---------
    + Transparent (a table anyone can rebuild), no functional-form assumptions, and total expected =
      total observed exactly.
    - Needs coarse categories: continuous risk is lost inside a band, and the number of cells grows
      multiplicatively, so small cells give noisy rates. Can't use many risk factors at once - the
      logistic model can.

    Parameters
    ----------
    strata : {column: bin edges (list) or None for "use as is"}. Default: age bands <65, 65-74, 75-84,
             85+; comorbidity 0, 1, 2, 3, 4+; prior admission as is.

    Returns (expected probability per patient aligned to ``patients``; dict n_cells, min_cell_n, overall_oe).
    """
    strata = strata or {"age": [0, 65, 75, 85, 200], "comorbidity_cnt": [-1, 0, 1, 2, 3, 99], "prior_admit_flag": None}
    cells = pd.DataFrame(index=patients.index)
    # Step 1: put each patient into a cell (binned or as-is per stratification variable).
    for col, edges in strata.items():
        cells[col] = patients[col] if edges is None else pd.cut(patients[col], edges, labels=False, include_lowest=True)
    key = cells.astype(str).agg("|".join, axis=1)
    # Step 2: the reference rate per cell, pooled over all providers.
    rate = patients[y].groupby(key).transform("mean")
    size = key.map(key.value_counts())
    return rate.rename("expected_p"), {"n_cells": int(key.nunique()), "min_cell_n": int(size.min()),
                                       "overall_oe": float(patients[y].sum() / rate.sum())}


def crude_rates(patients: pd.DataFrame, y: str = "readmit_flag", provider: str = "provider_id",
                alpha: float = 0.05) -> pd.DataFrame:
    """STANDARD for UNADJUSTED rates (process measures): crude rate per provider with an exact
    Clopper-Pearson CI. Pair with eb_beta_binomial (ALTERNATIVE) when small providers must be ranked.

    >>> crude_rates(pd.DataFrame({"provider_id": ["A"] * 10, "readmit_flag": [1] * 2 + [0] * 8}))[["n", "events", "rate"]].values.tolist()
    [[10.0, 2.0, 0.2]]
    """
    g = patients.groupby(provider)[y].agg(n="size", events="sum").reset_index()
    k, n = g["events"].to_numpy(float), g["n"].to_numpy(float)
    g["rate"] = k / n
    # Clopper-Pearson: beta quantiles, with the exact 0 / 1 bounds at k = 0 and k = n.
    g["ci_lo"] = np.where(k == 0, 0.0, stats.beta.ppf(alpha / 2, k, n - k + 1))
    g["ci_hi"] = np.where(k == n, 1.0, stats.beta.ppf(1 - alpha / 2, k + 1, n - k))
    return g.astype({"n": float, "events": float})


def oe_table(patients: pd.DataFrame, expected: pd.Series, y: str = "readmit_flag", provider: str = "provider_id",
             alpha: float = 0.05) -> pd.DataFrame:
    """Indirect standardization: per provider observed, expected, O/E with exact Poisson CI, crude and
    risk-standardized rate (RSR = O/E x overall rate).

    Healthcare context
    ------------------
    O/E answers "did this provider have more events than expected FOR ITS OWN PATIENTS?". It is
    not a league table: O/Es from providers with different case mix are not directly comparable
    (indirect standardization), but each is a fair comparison with the average.

    >>> pts = pd.DataFrame({"provider_id": ["A"] * 4 + ["B"] * 4, "readmit_flag": [1, 1, 0, 0, 1, 0, 0, 0]})
    >>> oe_table(pts, pd.Series([0.25] * 8))[["provider_id", "observed", "expected", "oe"]].values.tolist()
    [['A', 2, 1.0, 2.0], ['B', 1, 1.0, 1.0]]

    Common mistakes
    ---------------
    - Ranking providers on crude rates (ranks sicker-patient providers as worse).
    - Ranking on O/E point estimates without intervals: a 12-case provider tops or bottoms every list.
    - Fitting the risk model WITH provider effects and then computing "expected" from it.
    """
    d = patients.assign(_e=expected.to_numpy())
    # Per provider: cases, observed events, expected events (sum of patient probabilities).
    g = d.groupby(provider).agg(n_cases=(y, "size"), observed=(y, "sum"), expected=("_e", "sum")).reset_index()
    overall = d[y].mean()
    # O/E ratio.
    g["oe"] = g["observed"] / g["expected"]
    # Exact Poisson CI on the observed COUNT, divided by E -> CI on O/E.
    lo = stats.chi2.ppf(alpha / 2, 2 * g["observed"]) / 2
    hi = stats.chi2.ppf(1 - alpha / 2, 2 * (g["observed"] + 1)) / 2
    g["oe_lo"], g["oe_hi"] = np.nan_to_num(lo) / g["expected"], hi / g["expected"]
    g["crude_rate"] = g["observed"] / g["n_cases"]
    # Risk-standardized rate = O/E x overall rate (on the rate scale people expect).
    g["rsr"] = g["oe"] * overall
    g["observed"] = g["observed"].astype(int)
    return g


def funnel_limits(expected: np.ndarray, levels=(0.95, 0.998)) -> pd.DataFrame:
    """Exact Poisson control limits for O/E at each expected count (the funnel).

    Under 'no provider effect', O ~ Poisson(E); limits = Poisson quantiles / E. 95% ~ 2 SD ('warning'),
    99.8% ~ 3 SD ('alarm'). Returns expected, lo_<level>, hi_<level>.
    """
    e = np.asarray(expected, float)
    out = {"expected": e}
    # For each level: Poisson quantiles of O when O ~ Poisson(E), divided by E.
    for lv in levels:
        a = (1 - lv) / 2
        out[f"lo_{lv}"] = stats.poisson.ppf(a, e) / e
        out[f"hi_{lv}"] = stats.poisson.ppf(1 - a, e) / e
    return pd.DataFrame(out)


def funnel_flags(oe: pd.DataFrame, levels=(0.95, 0.998)) -> pd.DataFrame:
    """Add flag_<level> = -1 (better than limit), 0, +1 (worse) for each provider."""
    # Limits at each provider's own expected count.
    lim = funnel_limits(oe["expected"].to_numpy(), levels)
    out = oe.copy()
    for lv in levels:
        # +1 above the upper limit (worse), -1 below the lower limit (better), 0 inside.
        out[f"flag_{lv}"] = np.select([out["oe"] > lim[f"hi_{lv}"].to_numpy(), out["oe"] < lim[f"lo_{lv}"].to_numpy()], [1, -1], 0)
    return out


def funnel_flags_overdispersed(oe: pd.DataFrame, levels=(0.95, 0.998), winsor: float = 0.10) -> pd.DataFrame:
    """ALTERNATIVE to funnel_flags: funnel limits widened for overdispersion (Spiegelhalter random-effects).

    Healthcare context
    ------------------
    With many large providers, exact Poisson limits are so narrow that half of them fall "outside" -
    the real spread between providers (unmeasured case mix, coding, true quality) is larger than
    Poisson noise. Spiegelhalter (2005) estimates that extra between-provider variance tau^2 from
    winsorized z-scores and widens the limits to 1 +/- z x sqrt(1/E + tau^2), so only providers that
    are unusual RELATIVE TO THE NORMAL SPREAD get flagged.

    Trade-off
    ---------
    + Far fewer false alarms when overdispersion is present; flags read as "outlier among peers".
    - Normal approximation (poor for E < ~5); the widening also hides real quality differences that
      are common to many providers. Report phi (dispersion) so readers know which limits were used.

    Returns ``oe`` plus z_score and flag_od_<level>; attrs phi (dispersion) and tau2.
    """
    out = oe.copy()
    e, r = out["expected"].to_numpy(float), out["oe"].to_numpy(float)
    # Step 1: z-score of each O/E under the Poisson null (var(O/E) ~ 1/E).
    z = (r - 1) * np.sqrt(e)
    # Step 2: winsorize z at the given tails so true outliers don't inflate the dispersion estimate.
    lo_q, hi_q = np.quantile(z, [winsor, 1 - winsor])
    zw = np.clip(z, lo_q, hi_q)
    k = len(z)
    phi = float(np.mean(zw ** 2))
    # Step 3: additive random-effects variance tau^2 (DerSimonian-Laird style); 0 if no overdispersion.
    w = e
    tau2 = max(0.0, (k * phi - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum())) if phi > 1 else 0.0
    sd = np.sqrt(1 / e + tau2)
    out["z_score"] = (r - 1) / sd
    # Step 4: flag against normal limits on the widened SD.
    for lv in levels:
        zc = stats.norm.ppf(1 - (1 - lv) / 2)
        out[f"flag_od_{lv}"] = np.select([out["z_score"] > zc, out["z_score"] < -zc], [1, -1], 0)
    out.attrs["phi"], out.attrs["tau2"] = phi, float(tau2)
    return out


def eb_shrink_oe(oe: pd.DataFrame) -> pd.DataFrame:
    """STANDARD: empirical-Bayes (Poisson-gamma) shrinkage of O/E toward 1.

    Healthcare context
    ------------------
    A 12-case provider with 5 events has O/E ~2.5 - mostly luck. Shrinkage pulls each O/E toward 1
    in proportion to how little data it rests on: posterior mean = (O + a) / (E + a), where a is
    estimated from how much TRUE variation there is across providers. Reliability = E / (E + a).

    Steps
    -----
    1. Between-provider variance of true ratios: tau^2 = E-weighted var(O/E) - weighted mean of 1/E
       (observed spread minus Poisson noise; method of moments, floored at ~0).
    2. a = 1 / tau^2 (large a = little real variation = strong shrinkage).
    3. Posterior Gamma(O + a, E + a): mean and 95% interval; reliability E / (E + a).

    Same idea as the beta-binomial for unadjusted rates (eb_beta_binomial).
    """
    o, e = oe["observed"].to_numpy(float), oe["expected"].to_numpy(float)
    # Raw O/E per provider.
    r = o / e
    # Weights proportional to expected counts (bigger providers are more informative).
    w = e / e.sum()
    # Observed (weighted) variance of O/E across providers.
    var_r = float(np.sum(w * (r - np.sum(w * r)) ** 2))
    sampling = float(np.sum(w / e))                    # expected Poisson noise in O/E, same weights (= n / sum E)
    tau2 = max(var_r - sampling, 1e-6)                                                         # step 1
    # Gamma prior strength: little true variation (small tau^2) -> large a -> strong shrinkage.
    a = 1 / tau2                                                                               # step 2
    out = oe.copy()
    out["eb_oe"] = (o + a) / (e + a)                                                           # step 3
    # 95% interval from the posterior Gamma(O + a, rate E + a).
    out["eb_lo"] = stats.gamma.ppf(0.025, o + a, scale=1 / (e + a))
    out["eb_hi"] = stats.gamma.ppf(0.975, o + a, scale=1 / (e + a))
    # Reliability: share of the estimate that comes from the provider's own data.
    out["reliability"] = e / (e + a)
    out.attrs["tau2"], out.attrs["a"] = tau2, a
    return out


def eb_beta_binomial(events: pd.Series, n: pd.Series) -> pd.DataFrame:
    """Beta-binomial EB for UNADJUSTED rates: fit Beta(alpha, beta) by maximum likelihood, then
    posterior mean (k + alpha) / (n + alpha + beta). Use when no risk adjustment is appropriate
    (process measures, e.g. % visits documented)."""
    from scipy.optimize import minimize

    k, m = events.to_numpy(float), n.to_numpy(float)

    # Negative beta-binomial log-likelihood; parameters on the log scale keep alpha, beta > 0.
    def nll(x):
        al, be = np.exp(x)
        return -stats.betabinom.logpmf(k, m, al, be).sum()

    # Start the optimizer at the pooled rate with modest prior strength (alpha + beta = 20).
    p0 = k.sum() / m.sum()
    res = minimize(nll, np.log([p0 * 20, (1 - p0) * 20]), method="Nelder-Mead")
    # Fitted prior; posterior mean rate = (k + alpha) / (n + alpha + beta).
    al, be = np.exp(res.x)
    return pd.DataFrame({"raw_rate": k / m, "eb_rate": (k + al) / (m + al + be), "alpha": al, "beta": be})


# ---------------------------------------------------------------------------
# 2. ALTERNATIVE: hierarchical (mixed-effects) logistic model
# ---------------------------------------------------------------------------

def mixed_logistic_ratios(patients: pd.DataFrame, covariates: list[str] = RISK_COVARIATES, y: str = "readmit_flag",
                          provider: str = "provider_id") -> pd.DataFrame:
    """ALTERNATIVE: random-intercept logistic regression (statsmodels BinomialBayesMixedGLM, variational
    Bayes) -> predicted / expected ratio per provider (the CMS hospital-measure construction).

    Trade-off
    ---------
    + Estimates risk adjustment and provider effects JOINTLY (case-mix coefficients aren't distorted by
      providers that treat sicker patients); shrinkage comes from the model; standard in CMS measures.
    - Heavier to fit and explain; variational estimates are approximate (use lme4/SAS for production);
      reliability depends on the random-effect variance being estimated well (few providers = unstable).

    Returns provider_id, re_mean (log-odds effect), pe_ratio = sum p(with effect) / sum p(effect = 0).
    """
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    d = patients.copy()
    # Fixed effects for case mix + a random intercept per provider.
    model = BinomialBayesMixedGLM.from_formula(f"{y} ~ " + " + ".join(covariates), {"prov": f"0 + C({provider})"}, d)
    with warnings.catch_warnings():                 # VB often reports non-convergence at default tolerances;
        warnings.simplefilter("ignore")             # estimates are stable here (tested vs. truth) but approximate
        fit = model.fit_vb()
    # Posterior mean random effect per provider (names parsed from the 'C(provider)[...]' labels).
    re = pd.Series(fit.vc_mean, index=[re_.search(r"\[(?:T\.)?(.+)\]", n).group(1) for n in fit.model.vc_names])
    fe = fit.fe_mean
    X = sm.add_constant(d[covariates].astype(float)).to_numpy()
    # Linear predictor with the provider effect set to 0 (an average provider).
    lp0 = X @ fe
    d["_u"] = d[provider].map(re).fillna(0.0).to_numpy()
    # Predicted probability WITH the provider's effect, and expected WITHOUT it.
    d["_p1"] = 1 / (1 + np.exp(-(lp0 + d["_u"])))
    d["_p0"] = 1 / (1 + np.exp(-lp0))
    g = d.groupby(provider).agg(re_mean=("_u", "first"), p1=("_p1", "sum"), p0=("_p0", "sum")).reset_index()
    # Predicted / expected per provider (the CMS hospital-measure ratio).
    g["pe_ratio"] = g["p1"] / g["p0"]
    return g[[provider, "re_mean", "pe_ratio"]]


# ---------------------------------------------------------------------------
# 3. Benchmarks and plots
# ---------------------------------------------------------------------------

def benchmark_percentile(value: float, reference: pd.Series) -> dict:
    """Where a value falls in an external distribution (e.g. national HRRP excess readmission ratios)."""
    # Reference distribution (e.g. national excess readmission ratios); percentile rank and quartiles.
    r = reference.dropna().to_numpy()
    return {"n_reference": int(len(r)), "percentile": float(stats.percentileofscore(r, value, kind="mean")),
            "p25": float(np.percentile(r, 25)), "median": float(np.median(r)), "p75": float(np.percentile(r, 75))}


def estimation_error(estimates: pd.Series, truth: pd.Series) -> dict:
    """RMSE of log ratios vs. the truth and Spearman rank correlation (synthetic data only)."""
    # Compare on the log scale (ratios are multiplicative); skip non-finite values (O = 0).
    le, lt = np.log(estimates.to_numpy(float)), np.log(truth.to_numpy(float))
    ok = np.isfinite(le)
    return {"rmse_log": float(np.sqrt(np.mean((le[ok] - lt[ok]) ** 2))),
            "spearman": float(stats.spearmanr(estimates, truth).statistic)}


def funnel_plot(oe: pd.DataFrame, path, levels=(0.95, 0.998), value_col: str = "oe") -> None:
    """Save a funnel plot (O/E vs expected with Poisson limits). Needs matplotlib."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Expected-count grid spanning the providers, for smooth limit lines.
    grid = np.linspace(max(oe["expected"].min() * 0.8, 0.5), oe["expected"].max() * 1.05, 300)
    lim = funnel_limits(grid, levels)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    # Draw upper and lower limits for each level, the target line at 1, and the providers.
    for lv, ls in zip(levels, ("--", ":")):
        ax.plot(grid, lim[f"hi_{lv}"], "k" + ls, lw=1, label=f"{lv:.1%} limits")
        ax.plot(grid, lim[f"lo_{lv}"], "k" + ls, lw=1)
    ax.axhline(1.0, color="grey", lw=0.8)
    ax.scatter(oe["expected"], oe[value_col], s=14)
    ax.set_xlabel("expected events")
    ax.set_ylabel("observed / expected")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
