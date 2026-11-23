"""Analyses added in the second revision.

1. interventions   alternative fairness criteria as interventions under the SAME expected-loss
                   budget: equal approval rates (demographic parity), equal approval among
                   non-defaulters (equal opportunity), equal approval among defaulters
                   (equal false-positive rate). Outcomes: access, risk exposure and profit by group.
2. intersectional  sex x age cells on the real card accounts.
3. band_calibration  calibration by group in the PD band around the decision threshold
                   (the assumption behind Proposition 1).
4. drawdown        sensitivity of the synthetic study to risk-dependent use of the new credit.
5. card_profile    descriptive statistics of the real card data.

Run:  python -m cli.extensions     (writes results/18_ to results/22_)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import train_test_split

from .common import SEED, DATA, GAMMA, LGD, EAD_INC, EL_BUDGET_SHARE, FEATURES, save
from .generate import generate
from .model import fit_lr, fit_xgb, split, fairness
from .robustness import fit_scores, policies, table, N_SEEDS
from . import card

GRID = np.linspace(0.05, 0.95, 901)


def _budget(cal_va, e=EAD_INC):
    return EL_BUDGET_SHARE * (np.where(cal_va < GAMMA / LGD, cal_va * LGD * e, 0.0)).sum()


def _conditional_thresholds(S, cond):
    """Group thresholds that equalize the approval rate within the sub-population cond(y) on validation,
    at the largest common rate whose expected loss fits the budget."""
    raw_va, cal_va, Ava, yva = S["raw_va"], S["cal_va"], S["Ava"], S["yva"]
    budget = _budget(cal_va); best = None
    for q in GRID:
        t = [np.quantile(raw_va[(Ava == g) & cond(yva)], q) for g in (0, 1)]
        appr = np.where(Ava == 1, raw_va <= t[1], raw_va <= t[0])
        if (cal_va[appr] * LGD * EAD_INC).sum() <= budget:
            best = t
    return np.where(S["Ate"] == 1, S["raw_te"] <= best[1], S["raw_te"] <= best[0])


def _outcomes(S, a, ref):
    y, A, cal = S["yte"], S["Ate"], S["cal_te"]
    f = fairness(y, a, A)
    prof = lambda m: GAMMA * EAD_INC * ((y == 0) & m).sum() - LGD * EAD_INC * ((y == 1) & m).sum()
    out = {"approval_A0": f["approval_A0"], "approval_A1": f["approval_A1"], "dp_gap": f["dp_diff"],
           "eo_gap": f["tpr_gap"], "fpr_gap": f["fpr_gap"],
           "bad_rate_A0": float(y[a & (A == 0)].mean()), "bad_rate_A1": float(y[a & (A == 1)].mean()),
           "profit_pct": 100 * (prof(a) / prof(ref) - 1),
           "expected_loss_pct": 100 * (cal[a].sum() / cal[ref].sum() - 1),
           "realized_loss_pct": 100 * ((y[a] == 1).sum() / (y[ref] == 1).sum() - 1),
           "approvals_pct": 100 * (a.mean() / ref.mean() - 1)}
    return out


def _all_interventions(S):
    pol = policies(S); ref = pol["single"]
    masks = {"single": ref, "equal_approval": pol["recal"],
             "equal_opportunity": _conditional_thresholds(S, lambda y: y == 0),
             "equal_fpr": _conditional_thresholds(S, lambda y: y == 1)}
    return {k: _outcomes(S, m, ref) for k, m in masks.items()}, pol


def _band(S, tau):
    """Predicted minus observed default rate by group for accounts with calibrated PD within +-50% of tau."""
    y, A, cal = S["yte"], S["Ate"], S["cal_te"]
    band = (cal >= 0.5 * tau) & (cal <= 1.5 * tau); out = {}
    for g in (0, 1):
        m = band & (A == g)
        out[f"pred_A{g}"] = float(cal[m].mean()); out[f"obs_A{g}"] = float(y[m].mean())
        out[f"pred_minus_obs_A{g}"] = float(cal[m].mean() - y[m].mean()); out[f"n_A{g}"] = float(m.sum())
    return out


def _card_splits(n):
    X, y, groups = card.load()
    for i in range(n):
        seed = SEED + i; idx = np.arange(len(y))
        tr, tmp = train_test_split(idx, test_size=0.4, stratify=y, random_state=seed)
        va, te = train_test_split(tmp, test_size=0.5, stratify=y[tmp], random_state=seed)
        gb = fit_xgb(X.iloc[tr], y[tr], X.iloc[va], y[va], seed=seed)
        raw_va, raw_te = gb.predict_proba(X.iloc[va])[:, 1], gb.predict_proba(X.iloc[te])[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip").fit(raw_va, y[va])
        base = {"yva": y[va], "yte": y[te], "raw_va": raw_va, "raw_te": raw_te,
                "cal_va": iso.predict(raw_va), "cal_te": iso.predict(raw_te)}
        yield base, {g: (A[va], A[te]) for g, A in groups.items()}


def _orient(base, Ava, Ate):
    """Code the group with the lower single-threshold approval rate on validation as A = 1."""
    low = base["raw_va"] <= np.quantile(base["raw_va"], 0.5)
    if low[Ava == 1].mean() > low[Ava == 0].mean():
        Ava, Ate = 1 - Ava, 1 - Ate
    return {**base, "Ava": Ava, "Ate": Ate}


def interventions(n=N_SEEDS):
    syn = {}; band = []
    for i in range(n):
        seed = SEED + i
        S = fit_scores(generate(seed=seed), seed)
        res, pol = _all_interventions(S)
        for k, v in res.items():
            syn.setdefault(k, []).append(v)
        band.append(_band(S, pol["tau_cal"]))
        print("interventions seed", i, flush=True)
    out = {"synthetic": {k: table(v) for k, v in syn.items()}}
    bands = {"synthetic": table(band)}
    crd = {"sex": {}, "age": {}}; cband = {"sex": [], "age": []}
    for base, gr in _card_splits(n):
        for g, (Ava, Ate) in gr.items():
            S = _orient(base, Ava, Ate)
            res, pol = _all_interventions(S)
            for k, v in res.items():
                crd[g].setdefault(k, []).append(v)
            cband[g].append(_band(S, pol["tau_cal"]))
    for g in crd:
        out[f"card_{g}"] = {k: table(v) for k, v in crd[g].items()}
        bands[f"card_{g}"] = table(cband[g])
    save("18_fairness_interventions", out)
    save("20_band_calibration_by_group", bands)


def intersectional(n=N_SEEDS):
    """Four cells (sex x under-30) on the card accounts: gaps under a single threshold and under
    thresholds set for sex only, age only, and all four cells, always at the same budget."""
    rows = {k: [] for k in ("single", "sex_thresholds", "age_thresholds", "cell_thresholds")}
    cells_rows = []
    for base, gr in _card_splits(n):
        (sva, ste), (ava, ate) = gr["sex"], gr["age"]
        cva, cte = 2 * sva + ava, 2 * ste + ate                 # 0 F 30+, 1 F <30, 2 M 30+, 3 M <30
        raw_va, cal_va, raw_te, y = base["raw_va"], base["cal_va"], base["raw_te"], base["yte"]
        budget = _budget(cal_va)

        def by_group(gva, gte):
            best = None
            for q in GRID:
                t = {g: np.quantile(raw_va[gva == g], q) for g in np.unique(gva)}
                appr = raw_va <= np.vectorize(t.get)(gva)
                if (cal_va[appr] * LGD * EAD_INC).sum() <= budget:
                    best = t
            return raw_te <= np.vectorize(best.get)(gte)

        ref = policies({**base, "Ava": sva, "Ate": ste})["single"]
        masks = {"single": ref, "sex_thresholds": by_group(sva, ste), "age_thresholds": by_group(ava, ate),
                 "cell_thresholds": by_group(cva, cte)}
        prof = lambda m: GAMMA * EAD_INC * ((y == 0) & m).sum() - LGD * EAD_INC * ((y == 1) & m).sum()
        for k, m in masks.items():
            rates = [m[cte == c].mean() for c in range(4)]
            rows[k].append({"max_cell_gap": float(max(rates) - min(rates)), "sex_gap": float(abs(m[ste == 0].mean() - m[ste == 1].mean())),
                            "age_gap": float(abs(m[ate == 0].mean() - m[ate == 1].mean())),
                            "profit_pct": 100 * (prof(m) / prof(ref) - 1),
                            **{f"approval_cell_{c}": float(rates[c]) for c in range(4)}})
        cells_rows.append({**{f"share_cell_{c}": float((cte == c).mean()) for c in range(4)},
                           **{f"default_cell_{c}": float(y[cte == c].mean()) for c in range(4)}})
    save("19_intersectional_card", {"cells": {"0": "women, 30 and older", "1": "women, under 30", "2": "men, 30 and older", "3": "men, under 30"},
                                    "composition": table(cells_rows), **{k: table(v) for k, v in rows.items()}})


def drawdown(n=N_SEEDS):
    """Risk-dependent use of the increase: riskier accounts draw more of the new line.
    True exposure = EAD_INC * (0.5 + rank of true PD); the lender plans with its own PD ranks."""
    from scipy.stats import rankdata
    rows = []
    for i in range(n):
        seed = SEED + i
        df = generate(seed=seed, keep_truth=True); tr, va, te = split(df)
        ytr, yva, yte = tr["default"].values, va["default"].values, te["default"].values
        Ava, Ate = va["A"].values, te["A"].values
        lr = fit_lr(tr[FEATURES], ytr); gb = fit_xgb(tr[FEATURES], ytr, va[FEATURES], yva, seed=seed)
        raw_va, raw_te = gb.predict_proba(va[FEATURES])[:, 1], gb.predict_proba(te[FEATURES])[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip").fit(raw_va, yva)
        cal_va, cal_te = iso.predict(raw_va), iso.predict(raw_te)
        rk = lambda v: rankdata(v) / len(v)
        e_va = EAD_INC * (0.5 + rk(cal_va)); e_true = EAD_INC * (0.5 + rk(te["pd_true"].values))
        budget = EL_BUDGET_SHARE * np.where(cal_va < GAMMA / LGD, cal_va * LGD * e_va, 0.0).sum()
        el = lambda appr: (cal_va[appr] * LGD * e_va[appr]).sum()
        q_star = max(q for q in GRID if el(raw_va <= np.quantile(raw_va, q)) <= budget)
        single = raw_te <= np.quantile(raw_va, q_star)
        best = None
        for q in GRID:
            t0, t1 = np.quantile(raw_va[Ava == 0], q), np.quantile(raw_va[Ava == 1], q)
            if el(np.where(Ava == 1, raw_va <= t1, raw_va <= t0)) <= budget:
                best = (t0, t1)
        recal = np.where(Ate == 1, raw_te <= best[1], raw_te <= best[0])
        p_lr = lr.predict_proba(te[FEATURES])[:, 1]; lr_appr = p_lr <= np.quantile(p_lr, single.mean())
        prof = lambda m: (GAMMA * e_true[(yte == 0) & m]).sum() - (LGD * e_true[(yte == 1) & m]).sum()
        fb, fa = fairness(yte, single, Ate), fairness(yte, recal, Ate)
        rows.append({"approval_rate": float(single.mean()), "profit_gb_vs_lr_pct": 100 * (prof(single) / prof(lr_appr) - 1),
                     "dp_before": fb["dp_diff"], "dp_after": fa["dp_diff"], "recal_profit_pct": 100 * (prof(recal) / prof(single) - 1)})
        print("drawdown seed", i, flush=True)
    save("21_drawdown_sensitivity", {"n_seeds": n, "summary": table(rows)})


def card_profile():
    df = pd.read_csv(DATA / "uci_credit_card.csv"); df.columns = [c.strip().replace(".", " ") for c in df.columns]
    y = df["default payment next month"]
    vc = lambda s: {str(k): float(v) for k, v in s.value_counts(normalize=True).sort_index().items()}
    age_band = pd.cut(df["AGE"], [0, 29, 39, 49, 59, 120], labels=["21-29", "30-39", "40-49", "50-59", "60+"])
    X, _, _ = card.load()
    out = {"n": int(len(df)), "default_rate": float(y.mean()),
           "sex": vc(df["SEX"].map({1: "male", 2: "female"})), "default_by_sex": {k: float(v) for k, v in y.groupby(df["SEX"].map({1: "male", 2: "female"})).mean().items()},
           "age": {"min": int(df["AGE"].min()), "median": float(df["AGE"].median()), "max": int(df["AGE"].max())},
           "age_bands": vc(age_band), "default_by_age_band": {str(k): float(v) for k, v in y.groupby(age_band, observed=True).mean().items()},
           "education_codes": vc(df["EDUCATION"]), "marriage_codes": vc(df["MARRIAGE"]),
           "limit_quantiles": {str(q): float(df["LIMIT_BAL"].quantile(q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
           "utilization_last_month_median": float((df["BILL_AMT1"] / df["LIMIT_BAL"]).median()),
           "share_negative_bill": float((df["BILL_AMT1"] < 0).mean()),
           "share_delinquent_last_month": float((df["PAY_0"] > 0).mean()),
           "share_undocumented_education_codes": float(df["EDUCATION"].isin([0, 5, 6]).mean()),
           "share_undocumented_marriage_code": float((df["MARRIAGE"] == 0).mean()),
           "missing_values": int(df.isna().sum().sum()), "n_model_inputs": int(X.shape[1]), "model_inputs": list(X.columns)}
    save("22_card_data_profile", out)


def main(which=None):
    steps = {"profile": card_profile, "interventions": interventions, "intersectional": intersectional, "drawdown": drawdown}
    for k, f in steps.items():
        if which is None or k in which:
            f(); print("finished", k, flush=True)


if __name__ == "__main__":
    import sys
    main(sys.argv[1:] or None)
