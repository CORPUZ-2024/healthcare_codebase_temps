"""
Program ROI / cost offset: matched pre/post, difference-in-differences on PMPM, ROI, sensitivity.

    match_propensity + did_pmpm (ratio of sums, cluster-robust SE)  (STANDARD)
        vs  bootstrap_did (pair bootstrap CI)  and  two_part_did (logit x Gamma GLM)  (ALTERNATIVE)
    match_propensity  (STANDARD)  vs  match_exact (coarsened exact matching, no model)  (ALTERNATIVE)
    + member_periods, balance_table, naive_pre_post (what NOT to report), roi, tornado

Reading order: member_periods -> propensity_scores -> match_propensity -> balance_table ->
did_pmpm -> roi -> tornado. Each function says which bias it removes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

COVARIATES = ["age", "female_flag", "chronic_cnt", "log_risk", "log_pre_pmpm", "log_pre_last3_pmpm",
              "pre_last3_admit_flag"]

# ---------------------------------------------------------------------------
# 1. Align every member on an index month and summarise pre / post
# ---------------------------------------------------------------------------

def member_periods(panel: pd.DataFrame, members: pd.DataFrame, pre_months: int = 6, post_months: int = 6,
                   min_months: int = 4) -> pd.DataFrame:
    """One row per member: pre- and post-period paid, exposure and PMPM around the index month.

    Healthcare context
    ------------------
    Participants start a program on different dates, so time is re-expressed relative to each
    member's index month (rel_month = month - index). Non-participants get a pseudo-index drawn
    the same way, so both groups are observed over the same relative window. The index month
    itself is excluded: it usually contains the event that triggered the referral.

    Parameters
    ----------
    panel : member_id, month_idx, member_months, paid_amt, ip_admit_flag
    members : member_id, index_month_idx, treated_flag, age, sex_cd, lob_cd, chronic_cnt, risk_score

    Returns
    -------
    member_id, treated_flag, lob_cd, covariates (see COVARIATES), pre_paid_amt, pre_mm, pre_pmpm,
    pre_last3_paid_amt, pre_last3_mm, pre_last3_pmpm, pre_last3_admit_flag, post_paid_amt, post_mm, post_pmpm - only members with >= ``min_months`` of
    exposure in BOTH periods.

    Steps
    -----
    1. rel_month = month_idx - index_month_idx.
    2. pre = rel -pre_months..-1, post = rel 1..post_months; last-3-months PMPM kept separately
       and whether an admission happened there (the usual referral trigger).
    3. Sum paid and member-months per member and period; PMPM = paid / member-months.
    4. Keep members with enough exposure in both periods; build model covariates.

    Common mistakes
    ---------------
    - Calendar pre/post (Jan-Jun vs Jul-Dec) when enrollment is rolling.
    - Keeping members who leave right after enrolling: their post PMPM rests on 1 month.
    - Filling missing months with $0 (disenrolled is not "cost nothing").
    """
    # Attach each member's index month (real start for participants, pseudo-index for controls).
    p = panel.merge(members[["member_id", "index_month_idx"]], on="member_id")
    p["rel"] = p["month_idx"] - p["index_month_idx"]                                       # step 1
    p["period"] = np.select([p["rel"].between(-pre_months, -1), p["rel"].between(1, post_months)],
                            ["pre", "post"], default="")                                     # step 2
    # Drop the index month itself and months outside both windows.
    p = p[p["period"] != ""]
    agg = p.groupby(["member_id", "period"])[["paid_amt", "member_months"]].sum().unstack("period")   # step 3
    # Flatten the (measure, period) columns into pre_* and post_* columns.
    out = pd.DataFrame({"pre_paid_amt": agg[("paid_amt", "pre")], "pre_mm": agg[("member_months", "pre")],
                        "post_paid_amt": agg[("paid_amt", "post")], "post_mm": agg[("member_months", "post")]})
    # Last 3 pre months separately: captures the referral spike that drives regression to the mean.
    last3 = p[p["rel"].between(-3, -1)].groupby("member_id")[["paid_amt", "member_months"]].sum()
    out["pre_last3_paid_amt"], out["pre_last3_mm"] = last3["paid_amt"], last3["member_months"]
    out["pre_last3_pmpm"] = last3["paid_amt"] / last3["member_months"]
    # Admission in the last 3 pre months = the usual referral trigger (used for exact matching).
    if "ip_admit_flag" in p:
        adm = p[p["rel"].between(-3, -1)].groupby("member_id")["ip_admit_flag"].max()
        out["pre_last3_admit_flag"] = adm.reindex(out.index).fillna(0).astype(int)
    out = out[(out["pre_mm"] >= min_months) & (out["post_mm"] >= min_months)].copy()          # step 4
    # Period PMPMs as ratio of sums within member.
    out["pre_pmpm"] = out["pre_paid_amt"] / out["pre_mm"]
    out["post_pmpm"] = out["post_paid_amt"] / out["post_mm"]
    # Add member attributes, then build model covariates (log scales tame skewed cost and risk).
    out = out.reset_index().merge(members, on="member_id")
    out["female_flag"] = (out["sex_cd"] == "F").astype(int)
    out["log_risk"] = np.log(out["risk_score"])
    out["log_pre_pmpm"] = np.log1p(out["pre_pmpm"])
    out["log_pre_last3_pmpm"] = np.log1p(out["pre_last3_pmpm"].fillna(0))
    return out


# ---------------------------------------------------------------------------
# 2. Matching
# ---------------------------------------------------------------------------

def propensity_scores(mp: pd.DataFrame, covariates: list[str] = COVARIATES) -> pd.Series:
    """Logistic propensity score P(treated | covariates); returns the LOGIT of the score.

    Include pre-period cost (overall AND the last 3 months) and the referral trigger itself
    (an admission in the last 3 months): a control group without the same trigger won't regress
    to the mean the way participants do. Better still, match EXACTLY on the trigger.
    """
    # Design matrix with intercept.
    X = sm.add_constant(mp[covariates].astype(float))
    # Logistic model of treatment on pre-period covariates.
    fit = sm.Logit(mp["treated_flag"].astype(float), X).fit(disp=0)
    # Linear predictor = logit of the propensity score (matching is done on this scale).
    return pd.Series(X.to_numpy() @ fit.params.to_numpy(), index=mp.index, name="ps_logit")


def match_propensity(mp: pd.DataFrame, ps_logit: pd.Series, caliper_sd: float = 0.2,
                     exact_on: tuple = ("lob_cd",), seed: int = 0) -> pd.DataFrame:
    """STANDARD: 1:1 greedy nearest-neighbour match on the logit propensity score, without
    replacement, inside a caliper of ``caliper_sd`` x SD(logit), exact on ``exact_on`` columns.

    Healthcare context
    ------------------
    Program participants differ from everyone else (sicker, recently hospitalized). Comparing
    them to "all non-participants" credits the program with differences that were there before.
    Matching builds a comparison group that looked the same BEFORE the program.

    Returns
    -------
    The matched rows of ``mp`` plus pair_id and ps_logit. Treated members with no control inside
    the caliper are dropped (report how many: see checks.check_common_support).

    Steps
    -----
    1. Caliper = caliper_sd x SD of the logit score (Austin 2011 recommends 0.2).
    2. Visit treated members in random order (seeded); within the same exact-match cell pick the
       closest unused control; accept if |difference| <= caliper.

    Common mistakes
    ---------------
    - Matching on the probability instead of its logit (the caliper rule is on the logit).
    - Matching WITH replacement and then computing plain SEs (reused controls are correlated).
    - Forgetting to check balance afterwards - a matched sample is not automatically balanced.
    """
    # Attach the score to each member row.
    df = mp.assign(ps_logit=ps_logit)
    caliper = caliper_sd * float(df["ps_logit"].std())                                      # step 1
    # Seeded random visiting order: greedy matching depends on order.
    rng = np.random.default_rng(seed)
    keys = list(exact_on)
    pairs, pair_id = [], 0
    # Exact-match cells (e.g. same LOB and trigger); matching happens only within a cell.
    for _, cell in (df.groupby(keys) if keys else [(None, df)]):
        t = cell[cell["treated_flag"] == 1]
        c = cell[cell["treated_flag"] == 0]
        c_ps, c_idx = c["ps_logit"].to_numpy(), c.index.to_numpy()
        # Track used controls: matching WITHOUT replacement.
        used = np.zeros(len(c), dtype=bool)
        for ti in rng.permutation(t.index.to_numpy()):                                      # step 2
            if used.all():
                break
            # Distance on the logit score to every control in the cell; used controls are made ineligible.
            d = np.abs(c_ps - df.at[ti, "ps_logit"])
            d[used] = np.inf
            j = int(np.argmin(d))
            # Accept the nearest control only inside the caliper; otherwise this treated member stays unmatched.
            if d[j] <= caliper:
                used[j] = True
                pairs += [(ti, pair_id), (c_idx[j], pair_id)]
                pair_id += 1
    # Rebuild the matched sample with a pair_id for clustered SEs and pair bootstrap.
    idx, pid = zip(*pairs) if pairs else ((), ())
    out = df.loc[list(idx)].copy()
    out["pair_id"] = list(pid)
    return out.reset_index(drop=True)


def match_exact(mp: pd.DataFrame, exact_on: tuple = ("lob_cd", "pre_last3_admit_flag"),
                coarsen: dict | None = None, seed: int = 0) -> pd.DataFrame:
    """ALTERNATIVE: 1:1 exact matching on categorical (or coarsened continuous) covariates, no model.

    Healthcare context
    ------------------
    "Same line of business, same referral trigger, same age band, same pre-period cost quintile."
    Every pair is identical on the matching cells by construction, so balance on those variables is
    perfect and the method is easy to explain to clinicians and Finance (no propensity model). This
    is coarsened exact matching (CEM) when continuous covariates are binned first.

    Trade-off
    ---------
    + Transparent; exact balance on every matched cell; no model to misspecify.
    - The curse of dimensionality: every extra variable splits the cells, and treated members with no
      control in their cell are DROPPED. With several continuous covariates, most participants are
      lost, and the effect then describes an unrepresentative subset. Balance only holds at the
      resolution of the bins (residual imbalance within a bin remains).

    Parameters
    ----------
    mp : output of member_periods
    exact_on : columns matched exactly as they are
    coarsen : {column: bins} - an int = that many quantile bins, a list = explicit cut points.
              Default: age in 10-year bands, chronic_cnt capped at 3, pre-period PMPM quintiles.

    Returns the matched rows of ``mp`` plus pair_id and cell_id (same shape as match_propensity, so
    did_pmpm / bootstrap_did work unchanged).
    """
    coarsen = {"age": [0, 35, 45, 55, 65, 75, 200], "chronic_cnt": [-1, 0, 1, 2, 99], "log_pre_pmpm": 5} \
        if coarsen is None else coarsen
    df = mp.copy()
    keys = list(exact_on)
    # Step 1: bin each continuous covariate (quantile bins for an int, explicit edges for a list).
    for col, bins in coarsen.items():
        df[f"{col}_bin"] = (pd.qcut(df[col], bins, labels=False, duplicates="drop") if isinstance(bins, int)
                            else pd.cut(df[col], bins, labels=False, include_lowest=True))
        keys.append(f"{col}_bin")
    # Step 2: a cell = one combination of all exact and binned values.
    df["cell_id"] = df.groupby(keys, dropna=False).ngroup()
    rng = np.random.default_rng(seed)
    pairs, pair_id = [], 0
    for _, cell in df.groupby("cell_id"):
        # Step 3: within each cell, pair treated with randomly ordered controls 1:1 without replacement.
        t = rng.permutation(cell.index[cell["treated_flag"] == 1].to_numpy())
        c = rng.permutation(cell.index[cell["treated_flag"] == 0].to_numpy())
        for ti, ci in zip(t, c):                      # zip stops at the shorter list: extra treated are dropped
            pairs += [(ti, pair_id), (ci, pair_id)]
            pair_id += 1
    idx, pid = zip(*pairs) if pairs else ((), ())
    out = df.loc[list(idx)].copy()
    out["pair_id"] = list(pid)
    return out.drop(columns=[f"{c}_bin" for c in coarsen]).reset_index(drop=True)


def balance_table(before: pd.DataFrame, after: pd.DataFrame, covariates: list[str] = COVARIATES) -> pd.DataFrame:
    """Standardized mean differences (SMD) before and after matching; |SMD| < 0.1 = balanced.

    SMD = (mean_treated - mean_control) / sqrt((var_treated + var_control) / 2), using the
    BEFORE-matching variances in both columns so the denominator doesn't shrink with the sample.
    """
    rows = []
    # For each covariate: means after matching, and SMD before vs. after matching.
    for c in covariates:
        t0, c0 = before.loc[before["treated_flag"] == 1, c], before.loc[before["treated_flag"] == 0, c]
        t1, c1 = after.loc[after["treated_flag"] == 1, c], after.loc[after["treated_flag"] == 0, c]
        # Pooled SD from the BEFORE sample (fixed denominator); guard against 0.
        sd = np.sqrt((t0.var() + c0.var()) / 2) or 1.0
        rows.append({"covariate": c, "mean_treated": float(t1.mean()), "mean_control": float(c1.mean()),
                     "smd_before": float((t0.mean() - c0.mean()) / sd), "smd_after": float((t1.mean() - c1.mean()) / sd)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. Effect estimates
# ---------------------------------------------------------------------------

def naive_pre_post(mp: pd.DataFrame) -> float:
    """Participants' post PMPM minus pre PMPM. Shown ONLY to demonstrate the bias.

    It attributes regression to the mean (the referral spike fading) and secular trend to the
    program. Vendors' "savings" slides are often this number.
    """
    # Participants only: post PMPM - pre PMPM (ratio of sums), no comparison group.
    t = mp[mp["treated_flag"] == 1]
    return float(t["post_paid_amt"].sum() / t["post_mm"].sum() - t["pre_paid_amt"].sum() / t["pre_mm"].sum())


def _long(mp: pd.DataFrame) -> pd.DataFrame:
    # Reshape wide pre/post columns into two rows per member (post = 0/1).
    pre = mp.assign(post=0, pmpm=mp["pre_pmpm"], mm=mp["pre_mm"], paid=mp["pre_paid_amt"])
    post = mp.assign(post=1, pmpm=mp["post_pmpm"], mm=mp["post_mm"], paid=mp["post_paid_amt"])
    out = pd.concat([pre, post], ignore_index=True)
    # Interaction term treated x post: its coefficient is the DiD.
    out["tp"] = out["treated_flag"] * out["post"]
    return out


def did_pmpm(matched: pd.DataFrame, z: float = 1.96) -> dict:
    """STANDARD: difference-in-differences on PMPM in the matched sample.

    Healthcare context
    ------------------
    DiD = (post - pre) for participants MINUS (post - pre) for matched controls. The control
    change absorbs trend, seasonality and regression to the mean that both groups share.
    Negative = savings. Estimated as a weighted regression pmpm ~ treated + post + treated:post
    (weights = member-months, so the point estimate equals the ratio-of-sums DiD Finance can
    rebuild) with standard errors clustered by matched pair.

    Returns dict: did_pmpm, se, ci_lo, ci_hi, p_value, the four cell PMPMs, n_pairs.

    Common mistakes
    ---------------
    - Unweighted means of member PMPMs (a 1-month member counts as much as a 6-month one).
    - Ignoring pairing/clustering: two rows per member are not independent observations.
    - Reading DiD as causal without checking pre-period trends (checks.check_pre_trends).
    """
    # Long format: one row per member x period.
    lg = _long(matched)
    # Member-month-weighted DiD regression, SEs clustered by matched pair.
    fit = smf.wls("pmpm ~ treated_flag + post + tp", data=lg, weights=lg["mm"]).fit(
        cov_type="cluster", cov_kwds={"groups": lg["pair_id"]})
    # DiD estimate = coefficient on treated x post.
    b, se = float(fit.params["tp"]), float(fit.bse["tp"])
    # The four cell PMPMs (ratio of sums) so the DiD can be rebuilt by hand.
    cells = lg.groupby(["treated_flag", "post"]).apply(lambda g: g["paid"].sum() / g["mm"].sum(), include_groups=False)
    return {"did_pmpm": b, "se": se, "ci_lo": b - z * se, "ci_hi": b + z * se, "p_value": float(fit.pvalues["tp"]),
            "treated_pre": float(cells[(1, 0)]), "treated_post": float(cells[(1, 1)]),
            "control_pre": float(cells[(0, 0)]), "control_post": float(cells[(0, 1)]),
            "n_pairs": int(matched["pair_id"].nunique())}


def bootstrap_did(matched: pd.DataFrame, n_boot: int = 1_000, seed: int = 0, alpha: float = 0.05,
                  breakeven_savings_pmpm: float | None = None) -> dict:
    """ALTERNATIVE: percentile bootstrap CI for the matched DiD, resampling PAIRS.

    Trade-off
    ---------
    + No normality assumption: cost DiDs are driven by a few catastrophic members, and the
      sandwich SE can be optimistic with a skewed, small sample. The bootstrap shows asymmetry.
    + Resampling pairs keeps the matched structure (and both periods of each member) together.
    - Slower; doesn't account for uncertainty in the propensity model unless you re-match
      inside each replicate (not done here - usually a small effect for 1:1 matching).

    + Gives decision probabilities directly: P(any savings) and P(savings >= break-even).

    Returns dict: did_pmpm (point), ci_lo, ci_hi, se_boot, n_boot, prob_savings (share of
    replicates with DiD < 0), prob_breakeven (share with savings >= ``breakeven_savings_pmpm``, if given).
    """
    # Sum paid and exposure per pair x arm (the resampling unit is the PAIR).
    s = matched.groupby(["pair_id", "treated_flag"])[["pre_paid_amt", "pre_mm", "post_paid_amt", "post_mm"]].sum()
    s = s.unstack("treated_flag")
    # Arrays per (measure, arm) so a whole replicate is one vectorized sum.
    arr = {f"{k}_{t}": s[(k, t)].to_numpy() for k in ("pre_paid_amt", "pre_mm", "post_paid_amt", "post_mm") for t in (0, 1)}

    # DiD (ratio of sums) for a set of pair indices; works on a 2-D index array for all replicates at once.
    def did(ix):
        f = {k: v[ix].sum(axis=-1) for k, v in arr.items()}
        return ((f["post_paid_amt_1"] / f["post_mm_1"] - f["pre_paid_amt_1"] / f["pre_mm_1"])
                - (f["post_paid_amt_0"] / f["post_mm_0"] - f["pre_paid_amt_0"] / f["pre_mm_0"]))

    n = len(s)
    # Point estimate on the original pairs.
    point = float(did(np.arange(n)))
    # n_boot replicates: resample n pairs with replacement.
    reps = did(np.random.default_rng(seed).integers(0, n, size=(n_boot, n)))
    # Percentile CI, plus probabilities for decision makers.
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return {"did_pmpm": point, "ci_lo": float(lo), "ci_hi": float(hi), "se_boot": float(reps.std(ddof=1)),
            "n_boot": n_boot, "prob_savings": float((reps < 0).mean()),
            "prob_breakeven": float((-reps >= breakeven_savings_pmpm).mean()) if breakeven_savings_pmpm is not None else float("nan")}


def two_part_did(matched: pd.DataFrame, covariates: tuple = ("age", "chronic_cnt", "log_risk")) -> dict:
    """ALTERNATIVE: two-part model DiD - P(any cost) by logit x E[PMPM | cost > 0] by Gamma GLM (log link).

    Trade-off
    ---------
    + Respects the cost shape: a mass at $0 and a long right tail (see MEPS). The Gamma log-link
      model treats effects as proportional, which is how programs usually act on cost.
    + Separates "fewer people with any cost" from "lower cost among users" (two effects reported).
    - The DiD in dollars comes from recycled predictions (model-based), not a simple difference;
      misspecification of either part biases it. Harder to explain to Finance.

    Steps
    -----
    1. Long data (member x period). Part 1: logit any_cost ~ treated + post + tp + covariates.
    2. Part 2: Gamma(log) GLM pmpm ~ same, on rows with cost > 0, weights = member-months.
    3. For participants' post rows predict E[pmpm] = P(any) x E[pmpm | any] with tp = 1 (observed)
       and tp = 0 (counterfactual); the member-month-weighted mean difference is the effect.

    Returns dict: did_pmpm, part1_odds_ratio, part2_cost_ratio.
    """
    lg = _long(matched)
    # Part-1 outcome: any cost in the period.
    lg["any_cost"] = (lg["paid"] > 0).astype(float)
    rhs = "treated_flag + post + tp + " + " + ".join(covariates)
    p1 = smf.glm(f"any_cost ~ {rhs}", data=lg, family=sm.families.Binomial()).fit()                  # step 1
    pos = lg[lg["paid"] > 0]
    p2 = smf.glm(f"pmpm ~ {rhs}", data=pos, family=sm.families.Gamma(sm.families.links.Log()),
                 var_weights=pos["mm"]).fit()                                                            # step 2
    # Participants' post rows: observed (tp = 1) vs. counterfactual (tp = 0) predictions.
    tp_rows = lg[(lg["treated_flag"] == 1) & (lg["post"] == 1)]                                          # step 3
    cf_rows = tp_rows.assign(tp=0)
    # E[PMPM] = P(any cost) x E[PMPM | cost > 0] (recycled predictions).
    e1 = p1.predict(tp_rows) * p2.predict(tp_rows)
    e0 = p1.predict(cf_rows) * p2.predict(cf_rows)
    # Effect = member-month-weighted mean difference.
    w = tp_rows["mm"]
    return {"did_pmpm": float(np.average(e1 - e0, weights=w)), "part1_odds_ratio": float(np.exp(p1.params["tp"])),
            "part2_cost_ratio": float(np.exp(p2.params["tp"]))}


def pre_trend_test(panel: pd.DataFrame, matched: pd.DataFrame, pre_months: int = 6) -> dict:
    """Parallel-trends diagnostic: do participants' and controls' monthly PMPM slopes differ BEFORE the index?

    Fits pmpm ~ rel + treated + rel:treated on matched members' pre-period months (-pre_months..-1),
    weighted by member-months, SEs clustered by pair. A significant rel:treated slope means the
    groups were already diverging and DiD will attribute that divergence to the program.

    Caveat: the months right before the index hold the referral trigger by design (both groups,
    because matching is exact on it); a spike shared by both groups does not bias the slope test.

    Returns dict: slope_diff_pmpm_per_month, se, p_value.
    """
    # Matched members' monthly panel with their pair and index month.
    p = panel.merge(matched[["member_id", "pair_id", "treated_flag", "index_month_idx"]], on="member_id")
    p["rel"] = p["month_idx"] - p["index_month_idx"]
    # Pre-period months only; monthly PMPM.
    p = p[p["rel"].between(-pre_months, -1)].assign(pmpm=lambda d: d["paid_amt"] / d["member_months"])
    # Slope difference between arms (rel:treated), weighted by exposure, clustered by pair.
    fit = smf.wls("pmpm ~ rel * treated_flag", data=p, weights=p["member_months"]).fit(
        cov_type="cluster", cov_kwds={"groups": p["pair_id"]})
    k = "rel:treated_flag"
    return {"slope_diff_pmpm_per_month": float(fit.params[k]), "se": float(fit.bse[k]), "p_value": float(fit.pvalues[k])}


# ---------------------------------------------------------------------------
# 4. ROI and sensitivity
# ---------------------------------------------------------------------------

def roi(savings_pmpm: float, program_fee_pmpm: float, one_time_cost: float, participants: int,
        months_in_program: int) -> dict:
    """Gross savings, program cost, net savings, ROI and break-even savings PMPM.

    Healthcare context
    ------------------
    savings_pmpm is POSITIVE dollars saved per participant month (= -DiD). ROI = net / cost:
    0.5 means every $1 spent returns $1.50 gross ($0.50 net). Break-even savings PMPM is what the
    program must save to pay for itself: fee + one-time cost spread over the months in program.

    >>> r = roi(60.0, 25.0, 150.0, 100, 12)
    >>> r["gross_savings"], r["program_cost"], r["net_savings"], round(r["roi"], 3), r["breakeven_savings_pmpm"]
    (72000.0, 45000.0, 27000.0, 0.6, 37.5)

    Common mistakes
    ---------------
    - Quoting gross savings / cost as "ROI" (that's the savings-to-cost ratio, ROI + 1).
    - Applying a 6-month DiD to 12 months of program without saying so (effects can fade).
    - Using participants who ENROLLED rather than who ENGAGED (fees are often per engaged member).
    """
    # Participant months in the program.
    member_months = participants * months_in_program
    # Gross savings = savings PMPM x months.
    gross = savings_pmpm * member_months
    # Program cost = PMPM fee x months + one-time cost per participant.
    cost = program_fee_pmpm * member_months + one_time_cost * participants
    # Net savings, ROI = net / cost, and the break-even savings PMPM.
    net = gross - cost
    return {"gross_savings": float(gross), "program_cost": float(cost), "net_savings": float(net),
            "roi": float(net / cost) if cost else float("nan"),
            "savings_to_cost": float(gross / cost) if cost else float("nan"),
            "breakeven_savings_pmpm": float(program_fee_pmpm + one_time_cost / months_in_program)}


def tornado(base: dict, ranges: dict, metric: str = "net_savings") -> pd.DataFrame:
    """One-way sensitivity: vary each ROI input to its low/high value, others at base.

    ``base`` holds the keyword arguments of ``roi``; ``ranges`` maps some of them to (low, high).
    Returns input, low_value, high_value, metric_at_low, metric_at_high, swing - sorted by swing
    (the biggest bar goes on top of the tornado chart).
    """
    # Metric at base-case inputs.
    base_val = roi(**base)[metric]
    rows = []
    # One-way sensitivity: change one input to its low and high value, keep the rest at base.
    for k, (lo, hi) in ranges.items():
        at_lo, at_hi = roi(**{**base, k: lo})[metric], roi(**{**base, k: hi})[metric]
        rows.append({"input": k, "low_value": lo, "high_value": hi, "metric_at_low": at_lo, "metric_at_high": at_hi,
                     "swing": abs(at_hi - at_lo)})
    # Largest swing first (top bar of the tornado chart).
    out = pd.DataFrame(rows).sort_values("swing", ascending=False).reset_index(drop=True)
    out.attrs["base"] = base_val
    return out
