"""
Utilization profiling: how much care a population uses, of what kind, and how it is changing.

    rate_ci_poisson_exact       (STANDARD)  vs  rate_ci_cluster_bootstrap  (ALTERNATIVE)
    readmissions_per_index      (STANDARD)  vs  readmissions_per_1000      (ALTERNATIVE)
    trend_rolling12             (STANDARD)  vs  trend_yoy_same_month       (ALTERNATIVE)
    + describe_distribution (percentiles, CV), build_stays (transfer-aware), frequent_ed_users
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# 1. Events: stays, ED visits, visits
# ---------------------------------------------------------------------------

def build_stays(claims: pd.DataFrame, transfer_gap_days: int = 1) -> pd.DataFrame:
    """Collapse inpatient claims into STAYS (acute-to-acute transfers become one stay).

    Healthcare context
    ------------------
    One hospitalization can generate several claims (interim bills, a transfer to another
    hospital). Counting claims overstates admissions and fakes "readmissions" on the day of
    transfer. Rule used here: an admit within ``transfer_gap_days`` of the previous discharge
    continues the same stay.

    Returns member_id, stay_id, admit_dt, discharge_dt, los_days, paid_amt, n_claims
    """
    # Step 1: inpatient claims only, rolled up to one row per claim (lines summed) and ordered by admit date per member.
    ip = (claims[claims["service_category"] == "IP"]
          .groupby("claim_id", as_index=False)
          .agg(member_id=("member_id", "first"), admit_dt=("admit_dt", "first"),
               discharge_dt=("discharge_dt", "first"), paid_amt=("paid_amt", "sum"))
          .sort_values(["member_id", "admit_dt"]))
    # Step 2: previous claim's discharge date for the same member.
    prev_dis = ip.groupby("member_id")["discharge_dt"].shift()
    # Step 3: a new stay starts unless this admit is within transfer_gap_days of the previous discharge (transfer / interim bill).
    new_stay = prev_dis.isna() | (ip["admit_dt"] > prev_dis + pd.Timedelta(days=transfer_gap_days))
    # Step 4: number stays within member (cumulative count of "new stay" flags).
    ip["stay_seq"] = new_stay.groupby(ip["member_id"]).cumsum()
    # Step 5: collapse claims to stays: first admit, last discharge, total paid, number of claims.
    stays = ip.groupby(["member_id", "stay_seq"], as_index=False).agg(
        admit_dt=("admit_dt", "min"), discharge_dt=("discharge_dt", "max"),
        paid_amt=("paid_amt", "sum"), n_claims=("claim_id", "nunique"))
    # Length of stay in days; same-day stays count as 1 day (CMS convention).
    stays["los_days"] = (stays["discharge_dt"] - stays["admit_dt"]).dt.days.clip(lower=1)
    # Readable stay key: member_id-sequence.
    stays["stay_id"] = stays["member_id"] + "-" + stays["stay_seq"].astype(str)
    return stays.drop(columns="stay_seq")


def count_events(claims: pd.DataFrame) -> pd.DataFrame:
    """One row per event with member_id, event_type, event_dt.

    event_type: IP_ADMIT (from stays), ED_VISIT (distinct member+date of ED claims),
    OFFICE_VISIT (distinct member+date PROF/TELEHEALTH/PROF_HOME), HCBS_DAY (distinct
    member+date with HCBS services).
    """
    # IP admissions come from STAYS, not claims, so transfers are not double-counted.
    stays = build_stays(claims)
    parts = [stays.assign(event_type="IP_ADMIT", event_dt=stays["admit_dt"])[["member_id", "event_type", "event_dt"]]]
    # Helper: one event per distinct member + service date for the given categories (a visit-day).
    def daily(cats, name):
        c = claims[claims["service_category"].isin(cats)][["member_id", "svc_from_dt"]].drop_duplicates()
        return c.rename(columns={"svc_from_dt": "event_dt"}).assign(event_type=name)
    # ED visits, office-type visits (incl. telehealth and home), and HCBS service days.
    parts += [daily(["ED"], "ED_VISIT"), daily(["PROF", "TELEHEALTH", "PROF_HOME"], "OFFICE_VISIT"),
              daily(["HCBS"], "HCBS_DAY")]
    # Stack into one long event table: member_id, event_type, event_dt.
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------
# 2. Rates per 1,000 with confidence intervals
# ---------------------------------------------------------------------------

def rate_ci_poisson_exact(events: int, member_months: float, per: float = 12_000, alpha: float = 0.05) -> dict:
    """STANDARD: rate per 1,000 member-years with an exact (Garwood) Poisson CI.

    Healthcare context
    ------------------
    "ED visits per 1,000" = events / member-months x 12,000. The exact Poisson interval is the
    textbook CI for an event rate and behaves well for small counts.

    Caveat: it assumes events are independent. They aren't — a few members generate many ED
    visits (overdispersion) — so this CI is too narrow for utilization. See the alternative.

    >>> r = rate_ci_poisson_exact(10, 1_200)
    >>> round(r["rate"], 1), round(r["lo"], 1), round(r["hi"], 1)
    (100.0, 48.0, 183.9)
    """
    # Exact (Garwood) lower bound on the COUNT: chi2(alpha/2, 2k)/2; 0 when there are no events.
    lo = stats.chi2.ppf(alpha / 2, 2 * events) / 2 if events > 0 else 0.0
    # Exact upper bound on the count: chi2(1-alpha/2, 2(k+1))/2.
    hi = stats.chi2.ppf(1 - alpha / 2, 2 * (events + 1)) / 2
    # Scale factor: count -> rate per 1,000 member-years (12,000 member-months).
    k = per / member_months
    return {"events": int(events), "member_months": float(member_months), "rate": float(events * k),
            "lo": float(lo * k), "hi": float(hi * k)}


def rate_ci_cluster_bootstrap(member_events: pd.Series, member_mm: pd.Series, per: float = 12_000,
                              n_boot: int = 2_000, seed: int = 0, alpha: float = 0.05) -> dict:
    """ALTERNATIVE: resample MEMBERS (not events) to get a CI that respects overdispersion.

    Trade-off
    ---------
    + Honest width when a few members drive many events (typical for ED, IP, HCBS days).
    + No distributional assumption.
    - Slower; needs member-level data; unstable with very few members (< ~30).

    Parameters
    ----------
    member_events : events per member (index member_id; include zeros!)
    member_mm : member-months per member (same index)
    """
    # Align events to the exposure index; members with no events get 0 (they must stay in the resample).
    ev = member_events.reindex(member_mm.index, fill_value=0).to_numpy(float)
    mm = member_mm.to_numpy(float)
    # Seeded RNG so the CI is reproducible.
    rng = np.random.default_rng(seed)
    # Resample MEMBERS with replacement: n_boot draws of n members each.
    idx = rng.integers(0, len(ev), size=(n_boot, len(ev)))
    # Rate in each bootstrap sample = resampled events / resampled exposure (ratio of sums).
    boots = ev[idx].sum(axis=1) / mm[idx].sum(axis=1) * per
    # Point estimate on the full sample.
    rate = ev.sum() / mm.sum() * per
    # Percentile CI from the bootstrap distribution.
    return {"events": int(ev.sum()), "member_months": float(mm.sum()), "rate": float(rate),
            "lo": float(np.quantile(boots, alpha / 2)), "hi": float(np.quantile(boots, 1 - alpha / 2))}


def utilization_table(events: pd.DataFrame, member_months: pd.DataFrame, stays: pd.DataFrame) -> pd.DataFrame:
    """Per-1,000 rates for every event type, exact Poisson CI, plus ALOS and days per 1,000 for IP."""
    # Denominator: total member-months for the population.
    mm_total = member_months["member_months"].sum()
    rows = []
    # One row per event type: count -> rate per 1,000 with an exact Poisson CI.
    for et, g in events.groupby("event_type"):
        rows.append({"event_type": et, **rate_ci_poisson_exact(len(g), mm_total)})
    t = pd.DataFrame(rows)
    # Inpatient extras: average length of stay and days per 1,000.
    alos = stays["los_days"].mean() if len(stays) else np.nan
    t.loc[t["event_type"] == "IP_ADMIT", "alos_days"] = alos
    t.loc[t["event_type"] == "IP_ADMIT", "days_per_1000"] = stays["los_days"].sum() / mm_total * 12_000
    return t


# ---------------------------------------------------------------------------
# 3. Readmissions
# ---------------------------------------------------------------------------

def readmissions_per_index(stays: pd.DataFrame, enrollment_end: pd.Series, window_days: int = 30,
                           data_end: pd.Timestamp | None = None) -> pd.DataFrame:
    """STANDARD: all-cause 30-day readmission rate per index discharge.

    Healthcare context
    ------------------
    The hospital-quality convention (CMS HRRP / HEDIS PCR shape): every eligible discharge is
    an index; it "has a readmission" if the member is admitted again 1-``window_days`` days
    after discharge. A readmission can itself be the next index.

    Eligibility used here (simplified from the official specs):
      * the member must be enrolled through discharge + window (else we can't observe it)
      * the discharge must be at least ``window_days`` before the end of the data
    Not modelled: planned-readmission exclusions, deaths, risk adjustment (see t13 for O/E).

    Returns one row per index stay with readmit_flag and days_to_readmit.
    """
    # Step 1: order stays per member by admit date.
    s = stays.sort_values(["member_id", "admit_dt"]).copy()
    # Step 2: next admission for the same member (the potential readmission).
    s["next_admit_dt"] = s.groupby("member_id")["admit_dt"].shift(-1)
    # Step 3: gap from this discharge to the next admit.
    s["days_to_readmit"] = (s["next_admit_dt"] - s["discharge_dt"]).dt.days
    # Step 4: readmission = next admit 1..window_days after discharge (day 0 = transfer, excluded).
    s["readmit_flag"] = s["days_to_readmit"].between(1, window_days).astype(int)
    # Step 5: data end defaults to the last discharge observed.
    data_end = data_end or s["discharge_dt"].max()
    # End of the follow-up window for each index stay.
    win_end = s["discharge_dt"] + pd.Timedelta(days=window_days)
    # Step 6: eligible index = full window observable in the data AND member enrolled through the window.
    s["eligible_flag"] = ((win_end <= data_end) & (s["member_id"].map(enrollment_end) >= win_end)).astype(int)
    return s


def readmission_rate(index_stays: pd.DataFrame) -> dict:
    # Only eligible index stays enter the denominator.
    e = index_stays[index_stays["eligible_flag"] == 1]
    n, k = len(e), int(e["readmit_flag"].sum())
    # Wilson CI for the proportion readmitted.
    lo, hi = _wilson(k, n)
    return {"index_stays": n, "readmissions": k, "rate": k / n if n else np.nan, "lo": float(lo), "hi": float(hi)}


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    # Observed proportion.
    p = k / n
    # Wilson score interval: shrunk centre c and half-width h, both divided by d.
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def readmissions_per_1000(index_stays: pd.DataFrame, member_months: float) -> dict:
    """ALTERNATIVE: readmissions per 1,000 member-years (population-based).

    Trade-off
    ---------
    + Credits programs that prevent the FIRST admission too. A per-index rate can rise when a
      program keeps healthier people out of the hospital (the remaining admissions are sicker).
    + Natural for population-health and PMPM conversations.
    - Mixes admission frequency and readmission risk; not comparable to hospital quality
      measures.
    """
    # Numerator: all readmissions (no eligibility filter: population view); denominator: member-months.
    k = int(index_stays["readmit_flag"].sum())
    return rate_ci_poisson_exact(k, member_months)


# ---------------------------------------------------------------------------
# 4. Trend
# ---------------------------------------------------------------------------

def monthly_rates(events: pd.DataFrame, member_months: pd.DataFrame, event_type: str) -> pd.DataFrame:
    """Monthly rate per 1,000 for one event type. Months with exposure but zero events are
    kept as 0; months without exposure are reindexed to NaN (never silently dropped)."""
    # Step 1: events of the requested type, counted by calendar month.
    ev = events[events["event_type"] == event_type]
    num = ev.groupby(ev["event_dt"].dt.to_period("M")).size()
    # Step 2: exposure (member-months) by month.
    den = member_months.groupby("month")["member_months"].sum()
    # Step 3: complete month index so months with exposure but no events show 0, not a gap.
    full = pd.period_range(den.index.min(), den.index.max(), freq="M")
    out = pd.DataFrame({"events": num.reindex(full, fill_value=0), "member_months": den.reindex(full)})
    # Step 4: monthly rate per 1,000 member-years.
    out["rate_per_1000"] = out["events"] / out["member_months"] * 12_000
    out.index.name = "month"
    return out


def trend_rolling12(monthly: pd.DataFrame, incomplete_after: pd.Period | None = None) -> pd.DataFrame:
    """STANDARD: rolling-12-month rate (sum of events / sum of exposure over 12 months).

    + Removes seasonality and smooths small-number noise; the usual executive trend line.
    Months after ``incomplete_after`` (claims runout) are set to NaN, not plotted as a dip.
    """
    m = monthly.copy()
    # Blank out immature months (claims runout) so they don't show up as a fake drop.
    if incomplete_after is not None:
        m.loc[m.index > incomplete_after, ["events", "member_months", "rate_per_1000"]] = np.nan
    # Sum numerator and denominator over 12 months separately (ratio of sums, not mean of rates).
    r = m[["events", "member_months"]].rolling(12, min_periods=12).sum()
    # Rolling-12 rate; NaN until 12 complete months are available.
    m["r12_rate_per_1000"] = r["events"] / r["member_months"] * 12_000
    return m


def trend_yoy_same_month(monthly: pd.DataFrame, incomplete_after: pd.Period | None = None) -> pd.DataFrame:
    """ALTERNATIVE: compare each month with the same month last year (% change).

    Trade-off
    ---------
    + Reacts within a month (R12 lags by ~6 months), still controls for seasonality.
    - Noisy for small populations; a single unusual month last year distorts this year.
    """
    m = monthly.copy()
    # Blank out immature months first.
    if incomplete_after is not None:
        m.loc[m.index > incomplete_after, "rate_per_1000"] = np.nan
    # % change vs. the same month 12 rows earlier (index is monthly and contiguous).
    m["yoy_pct"] = m["rate_per_1000"] / m["rate_per_1000"].shift(12) - 1
    return m


# ---------------------------------------------------------------------------
# 5. Descriptive distribution + high utilizers
# ---------------------------------------------------------------------------

def describe_distribution(values: pd.Series) -> dict:
    """Summary statistics used before any modelling: count, mean, median, percentiles, SD, CV.

    Cost and utilization are right-skewed: expect mean >> median and CV > 1.
    """
    # Drop missing values; zeros are kept (they matter for skewed cost data).
    v = values.dropna()
    # Percentiles used for skew checks and truncation choices.
    q = v.quantile([0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
    # CV = SD / mean; share_zero shows how many members had no use at all.
    return {"n": int(len(v)), "mean": float(v.mean()), "median": float(q[0.5]), "sd": float(v.std(ddof=1)),
            "cv": float(v.std(ddof=1) / v.mean()) if v.mean() else np.nan,
            "p10": float(q[0.1]), "p25": float(q[0.25]), "p75": float(q[0.75]), "p90": float(q[0.9]),
            "p99": float(q[0.99]), "share_zero": float((v == 0).mean())}


def frequent_ed_users(events: pd.DataFrame, threshold: int = 4, window: str = "365D") -> pd.DataFrame:
    """Members with >= ``threshold`` ED visits in any rolling ``window`` — a common care-management
    referral rule. Returns member_id, max_visits_in_window."""
    # ED visit events in date order (rolling windows need sorted time).
    ed = events[events["event_type"] == "ED_VISIT"].sort_values("event_dt")
    if ed.empty:
        return pd.DataFrame(columns=["member_id", "max_visits_in_window"])
    # Per member: number of ED visits in the trailing window ending at each visit.
    roll = (ed.set_index("event_dt").groupby("member_id")["event_type"]
            .rolling(window).count().rename("n").reset_index())
    # Peak count in any window per member; keep members at or above the threshold.
    top = roll.groupby("member_id")["n"].max().astype(int)
    return top[top >= threshold].rename("max_visits_in_window").reset_index()
