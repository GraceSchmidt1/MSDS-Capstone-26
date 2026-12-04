#!/usr/bin/env python3
"""
Report review checks: the descriptive table, the Stage 2 verdict checks, the count model, power, the reach-only
baselines, the time split and the reach comparison behind the written report (Table 2, Tables A1 reach-only rows,
A4, A5, and the power and reach figures in §4).

    python -m modeling.run_review_checks --tag review_checks          (from the repo root)

Writes outputs/runs/<YYYY-MM-DD>_<tag>/ containing
    run_info.json            master + sha256, git commit, config snapshot, versions, seed
    descriptives.csv         per platform: posts with a rate, format counts, impressions and rate (Table 2)
    label_check.csv          per platform: median lift, share that beat their reach, agreement with "lift > 0"
    verdict_checks.csv       key options under the reach-curve variants: difference vs Image, CI, share beat, verdict
    verdict_changes.csv      every verdict that differs from the main run, per variant
    q3_document_test.csv     LinkedIn Documents vs Image posts of the same quarter; Image Q3 vs earlier
    count_model.csv          negative binomial (and Poisson) interactions ratios per format, offset log(impressions)
    power.csv                smallest detectable difference in lift (80% power, alpha 0.05, two-sided)
    reach_only_cv.csv        cross-validated R² of the rate from reach alone (line and spline), 5×10 splits
    time_split.csv           trained up to 2026-06-30, tested Jul–Sep 2026: R² and AUC
    linkedin_reach.csv       LinkedIn impressions and interactions by format and period
    quarters.csv             share beating reach and mean lift by platform × quarter
    quarter_tests.csv        Instagram Q2 vs Q3 lift (Welch) and share (Fisher)
    reach_drop.csv           LinkedIn's Q3 reach drop: monthly medians and the explanations checked (boost, timing,
                             data source, export age, and Q3's impressions ratio after format, pillar, boost and timing)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.preprocessing import SplineTransformer
from statsmodels.stats.power import TTestIndPower

import modeling.recommend as R
from modeling.classify import forest_fit_predict, penalized_fit_predict
from modeling.features import DEFAULT_CONFIG, REPO_ROOT, build_features, file_sha256, load_config, load_master, prepare_posts
from modeling.models import cv_score, cv_splits, ols_fit_predict, regularized_fit_predict
from modeling.run_regression import git_info, package_versions
from modeling.targets import make_label_rule

PLATFORMS = ["Facebook", "Instagram", "LinkedIn"]
KEY_OPTIONS = [("LinkedIn", "Document"), ("LinkedIn", "Link"), ("LinkedIn", "Multi-Image"),
               ("Instagram", "Carousel"), ("Instagram", "Video"), ("Facebook", "Link")]
Q3_START, TRAIN_END = "2026-07-01", "2026-06-30"


def performance_by_platform(prepared, config):
    """Per post: rate, typical rate for its reach, lift, beat, with date, format, impressions and quarter."""
    P = prepared.set_index("MASTER_ROW")
    out = {}
    for p in PLATFORMS:
        d = R.performance(build_features(prepared, p, config), config)
        d = d.join(P[["DATE", "FORMAT", "IMPRESSIONS"]])
        d["Q"] = pd.PeriodIndex(pd.to_datetime(d["DATE"]), freq="Q").astype(str)
        d["interactions"] = d["rate"] / 100 * d["IMPRESSIONS"]
        out[p] = d
    return out


def descriptives(prepared, perf):
    rows = []
    for p, d in perf.items():
        allp = prepared[prepared["PLATFORM"] == p]
        rows.append({"platform": p, "posts_with_rate": len(d), "posts_in_master": len(allp),
                     "formats": ", ".join(f"{k} {v}" for k, v in d["FORMAT"].value_counts().items()),
                     "impressions_median": d["IMPRESSIONS"].median(), "impressions_q1": d["IMPRESSIONS"].quantile(.25),
                     "impressions_q3": d["IMPRESSIONS"].quantile(.75), "rate_mean": d["rate"].mean(),
                     "rate_median": d["rate"].median()})
    return pd.DataFrame(rows)


def label_check(perf):
    return pd.DataFrame([{"platform": p, "posts": len(d), "median_lift": d["lift"].median(),
                          "share_beat": d["beat"].mean(), "share_lift_above_zero": (d["lift"] > 0).mean(),
                          "agreement_beat_vs_lift_above_zero": (d["beat"] == (d["lift"] > 0)).mean()}
                         for p, d in perf.items()])


def verdict_checks(prepared, config):
    """Rerun the tool's verdicts with the reach curve's ends tamed in three ways."""
    original = R.performance

    def clipped(fs, cfg):
        p = original(fs, cfg)
        e = p["expected_rate"].clip(lower=0)
        return p.assign(expected_rate=e, lift=p["rate"] - e)

    largest = prepared.loc[prepared.groupby("PLATFORM")["IMPRESSIONS"].idxmax(), "MASTER_ROW"]
    variants = {"Main (as reported)": (prepared, None),
                "Reach curve clipped at 0": (prepared, clipped),
                "Posts under 5 impressions dropped": (prepared[prepared["IMPRESSIONS"] >= 5], None),
                "Also each platform's largest post dropped":
                    (prepared[(prepared["IMPRESSIONS"] >= 5) & ~prepared["MASTER_ROW"].isin(largest)], None)}
    options = {}
    for name, (prep_v, patch) in variants.items():
        R.performance = patch or original
        try:
            options[name] = pd.concat([R.recommendations(prep_v, build_features(prep_v, p, config), config)[0]
                                       for p in PLATFORMS]).set_index(["platform", "factor", "option"])
        finally:
            R.performance = original
    base = options["Main (as reported)"]["verdict"]
    key, changes = [], []
    for name, o in options.items():
        for plat, opt in KEY_OPTIONS:
            r = o.loc[(plat, "Format", opt)]
            key.append({"variant": name, "posts_in_variant": len(variants[name][0]), "platform": plat, "option": opt,
                        "posts": r["posts"], "diff_vs_image": r["diff_vs_baseline"], "ci_lo": r["diff_ci_lo"],
                        "ci_hi": r["diff_ci_hi"], "share_beat": r["share_beat"], "p_bh": r["p_bh"],
                        "verdict": r["verdict"]})
        b = base.reindex(o.index)
        for idx in o.index[o["verdict"] != b]:
            changes.append({"variant": name, "platform": idx[0], "factor": idx[1], "option": idx[2],
                            "main_verdict": b[idx], "variant_verdict": o.loc[idx, "verdict"]})
    return pd.DataFrame(key), pd.DataFrame(changes, columns=["variant", "platform", "factor", "option",
                                                             "main_verdict", "variant_verdict"])


def q3_document_test(perf, seed, n_boot=2000):
    rng = np.random.default_rng(seed)
    L = perf["LinkedIn"]
    q3 = L[pd.to_datetime(L["DATE"]) >= Q3_START]

    def compare(name, a, b):
        diffs = rng.choice(a, (n_boot, len(a))).mean(1) - rng.choice(b, (n_boot, len(b))).mean(1)
        return {"comparison": name, "n_a": len(a), "n_b": len(b), "mean_a": a.mean(), "mean_b": b.mean(),
                "diff": a.mean() - b.mean(), "ci_lo": np.percentile(diffs, 2.5), "ci_hi": np.percentile(diffs, 97.5),
                "welch_p": stats.ttest_ind(a, b, equal_var=False).pvalue}

    doc = q3.loc[q3["FORMAT"] == "Document", "lift"].to_numpy()
    img_q3 = q3.loc[q3["FORMAT"] == "Image", "lift"].to_numpy()
    img_pre = L.loc[(L["FORMAT"] == "Image") & (pd.to_datetime(L["DATE"]) < Q3_START), "lift"].to_numpy()
    return pd.DataFrame([compare("Q3 Document vs Q3 Image", doc, img_q3),
                         compare("Q3 Image vs earlier Image", img_q3, img_pre)])


def count_model(prepared, config):
    rows = []
    for p in PLATFORMS:
        fs = build_features(prepared, p, config)
        imp = 2 ** fs.X["log2_impressions"]
        y = np.round(fs.y * imp / 100).astype(int)
        X = sm.add_constant(fs.X)
        nb = sm.NegativeBinomial(y, X, offset=np.log(imp)).fit(disp=0, maxiter=500, cov_type="HC0")
        po = sm.GLM(y, X, family=sm.families.Poisson(), offset=np.log(imp)).fit(cov_type="HC0")
        fmt = [c for c in fs.X.columns if c.startswith("Format:")]
        joint = nb.wald_test(np.eye(len(nb.params))[[list(nb.params.index).index(c) for c in fmt]], scalar=True)
        ci = np.exp(nb.conf_int())
        for c in fmt:
            rows.append({"platform": p, "option": c.split(":", 1)[1], "nb_ratio": np.exp(nb.params[c]),
                         "nb_ci_lo": ci.loc[c, 0], "nb_ci_hi": ci.loc[c, 1], "nb_p": nb.pvalues[c],
                         "poisson_ratio": np.exp(po.params[c]), "poisson_p": po.pvalues[c],
                         "format_joint_wald_p": float(joint.pvalue)})
    return pd.DataFrame(rows)


def power(perf):
    pw, rows = TTestIndPower(), []
    for p, d in perf.items():
        sd, n = d["lift"].std(ddof=1), len(d)
        for name, n1, ratio in [("even split", n / 2, 1.0), ("tag on 20% of posts", 0.2 * n, 4.0)]:
            g = pw.solve_power(nobs1=n1, ratio=ratio, alpha=.05, power=.8)
            rows.append({"platform": p, "comparison": name, "posts": n, "sd_lift": sd, "hedges_g": g, "points": g * sd})
        fmt = d["FORMAT"].value_counts()
        b = d.loc[d["FORMAT"] == "Image", "lift"]
        for k, v in fmt.items():
            if k == "Image" or v < 10:
                continue
            a = d.loc[d["FORMAT"] == k, "lift"]
            s = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
            g = pw.solve_power(nobs1=v, ratio=fmt["Image"] / v, alpha=.05, power=.8)
            rows.append({"platform": p, "comparison": f"{k} ({v}) vs Image ({fmt['Image']})", "posts": n,
                         "sd_lift": s, "hedges_g": g, "points": g * s})
    return pd.DataFrame(rows)


def reach_only_cv(prepared, config):
    def spline_only(X_tr, y_tr, X_te, groups_tr=None):
        s = SplineTransformer(n_knots=4, degree=3, knots="quantile", extrapolation="linear",
                              include_bias=False).fit(X_tr[:, :1])
        return ols_fit_predict(s.transform(X_tr[:, :1]), y_tr, s.transform(X_te[:, :1]))

    def line_only(X_tr, y_tr, X_te, groups_tr=None):
        return ols_fit_predict(X_tr[:, :1], y_tr, X_te[:, :1])

    rows = []
    for p in PLATFORMS + ["pooled"]:
        fs = build_features(prepared, p, config)
        assert fs.X.columns[0] == "log2_impressions", fs.X.columns[:3]
        splits = cv_splits(fs, 5, 10, config["seed"])
        for name, fn in [("reach only, straight line", line_only), ("reach only, spline", spline_only)]:
            r2 = cv_score(fs, splits, fn).r2
            rows.append({"platform": p, "model": name, "r2_mean": r2.mean(), "r2_sd": r2.std()})
    return pd.DataFrame(rows)


def time_split(prepared, config):
    P = prepared.set_index("MASTER_ROW")
    label = config["classification"]["main_label"]

    def sub(fs, idx):
        return replace(fs, X=fs.X.loc[idx], y=fs.y.loc[idx], groups=fs.groups.loc[idx])

    rows = []
    for p in PLATFORMS:
        fs = build_features(prepared, p, config)
        d = pd.to_datetime(P.loc[fs.X.index, "DATE"])
        tr, te = sub(fs, fs.X.index[d <= TRAIN_END]), sub(fs, fs.X.index[d > TRAIN_END])
        Xtr, Xte, g = tr.X.to_numpy(), te.X.to_numpy(), tr.groups.to_numpy()
        en = regularized_fit_predict("Elastic net", config)(Xtr, tr.y.to_numpy(), Xte, g)
        reach = ols_fit_predict(Xtr[:, :1], tr.y.to_numpy(), Xte[:, :1])
        rule = make_label_rule(label, config).fit(tr)
        ytr, yte = rule.label(tr), rule.label(te)
        ridge = penalized_fit_predict("Ridge logistic", config)(Xtr, ytr, Xte, g)
        forest = forest_fit_predict(config)(Xtr, ytr, Xte)
        row = {"platform": p, "train_posts": len(tr.y), "test_posts": len(te.y), "test_share_beat": float(np.mean(yte)),
               "r2_elastic_net": r2_score(te.y, en), "r2_reach_only": r2_score(te.y, reach),
               "auc_ridge_logistic": roc_auc_score(yte, ridge), "auc_random_forest": roc_auc_score(yte, forest),
               "auc_ridge_without_documents": np.nan, "auc_forest_without_documents": np.nan}
        nd = (P.loc[te.X.index, "FORMAT"] != "Document").to_numpy()
        if not nd.all():
            row["auc_ridge_without_documents"] = roc_auc_score(yte[nd], ridge[nd])
            row["auc_forest_without_documents"] = roc_auc_score(yte[nd], forest[nd])
        rows.append(row)
    return pd.DataFrame(rows)


def linkedin_reach(perf):
    L = perf["LinkedIn"]
    q3 = pd.to_datetime(L["DATE"]) >= Q3_START
    groups = {"Q3 Document": q3 & (L["FORMAT"] == "Document"), "Q3 Image": q3 & (L["FORMAT"] == "Image"),
              "Q3 all other formats": q3 & (L["FORMAT"] != "Document"), "Earlier Image": ~q3 & (L["FORMAT"] == "Image"),
              "All-year Image": L["FORMAT"] == "Image"}
    rows = [{"group": k, "posts": int(m.sum()), "impressions_median": L.loc[m, "IMPRESSIONS"].median(),
             "impressions_q1": L.loc[m, "IMPRESSIONS"].quantile(.25), "impressions_q3": L.loc[m, "IMPRESSIONS"].quantile(.75),
             "interactions_median": L.loc[m, "interactions"].median(), "rate_median": L.loc[m, "rate"].median()}
            for k, m in groups.items()]
    for qtr, d in L.groupby("Q"):
        rows.append({"group": f"All LinkedIn posts {qtr}", "posts": len(d), "impressions_median": d["IMPRESSIONS"].median(),
                     "impressions_q1": d["IMPRESSIONS"].quantile(.25), "impressions_q3": d["IMPRESSIONS"].quantile(.75),
                     "interactions_median": d["interactions"].median(), "rate_median": d["rate"].median()})
    out = pd.DataFrame(rows)
    out["mann_whitney_p_q3_document_vs_q3_image"] = np.nan
    out.loc[0, "mann_whitney_p_q3_document_vs_q3_image"] = stats.mannwhitneyu(
        L.loc[groups["Q3 Document"], "IMPRESSIONS"], L.loc[groups["Q3 Image"], "IMPRESSIONS"]).pvalue
    return out


def quarters(perf):
    q = pd.concat([d.groupby("Q").agg(posts=("beat", "size"), beat=("beat", "sum"), share_beat=("beat", "mean"),
                                      mean_lift=("lift", "mean"), impressions_median=("IMPRESSIONS", "median"))
                   .reset_index().assign(platform=p) for p, d in perf.items()])
    I = perf["Instagram"]
    a, b = I[I["Q"] == "2026Q3"], I[I["Q"] == "2026Q2"]
    tests = pd.DataFrame([{"platform": "Instagram", "comparison": "2026Q3 vs 2026Q2",
                           "share_beat_q3": a["beat"].mean(), "share_beat_q2": b["beat"].mean(),
                           "lift_welch_p": stats.ttest_ind(a["lift"], b["lift"], equal_var=False).pvalue,
                           "share_fisher_p": stats.fisher_exact([[a["beat"].sum(), (1 - a["beat"]).sum()],
                                                                 [b["beat"].sum(), (1 - b["beat"]).sum()]])[1]}])
    return q[["platform", "Q", "posts", "beat", "share_beat", "mean_lift", "impressions_median"]], tests


def reach_drop(prepared):
    """LinkedIn reach fell in Q3 2026: which recorded factors could explain it? One row per check."""
    L = prepared[prepared["PLATFORM"] == "LinkedIn"].copy()
    date = pd.to_datetime(L["DATE"])
    L["Q"] = pd.PeriodIndex(date, freq="Q").astype(str)
    L["month"] = date.dt.to_period("M").astype(str)
    L["export_age_days"] = (pd.to_datetime(L["SOURCE_PULL_DATE"]) - date).dt.days
    L["log_impressions"] = np.log(L["IMPRESSIONS"].clip(lower=1))
    L["q3"] = (L["Q"] == "2026Q3").astype(int)
    rows = []

    def add(check, group, d, **extra):
        rows.append({"check": check, "group": group, "posts": len(d), "impressions_median": d["IMPRESSIONS"].median(),
                     **extra})

    for m, d in L.groupby("month"):
        add("by month", m, d, boosted_posts=int(d["BOOSTED"].sum()))
    for q, d in L.groupby("Q"):
        gaps = pd.to_datetime(d["DATE"]).sort_values().diff().dt.days
        add("by quarter", q, d, boosted_posts=int(d["BOOSTED"].sum()), median_days_between_posts=gaps.median(),
            share_weekend=d["WEEKEND"].mean(), share_after_11=d["AFTER_11"].mean(),
            median_export_age_days=d["export_age_days"].median())
        add("Image posts by quarter", q, d[d["FORMAT"] == "Image"])
    q3 = L[L["Q"] == "2026Q3"]
    for src, d in q3.groupby("ENGAGEMENT_SOURCE"):
        add("Q3 by data source", src, d)
    native = q3[q3["ENGAGEMENT_SOURCE"] != "Loomly"]
    rho = stats.spearmanr(native["export_age_days"], native["IMPRESSIONS"])
    for old, d in native.groupby(native["export_age_days"] >= 40):
        add("Q3 native by export age", "40+ days" if old else "under 40 days", d,
            spearman_age_vs_impressions=rho.statistic, spearman_p=rho.pvalue)
    for name, formula in [("unadjusted", "log_impressions ~ q3"),
                          ("adjusted", "log_impressions ~ q3 + C(FORMAT) + C(CONTENT_PILLAR) + BOOSTED + WEEKEND + AFTER_11")]:
        fit = smf.ols(formula, L).fit(cov_type="HC3")
        lo, hi = np.exp(fit.conf_int().loc["q3"])
        rows.append({"check": "Q3 impressions ratio vs earlier (log-impressions OLS, HC3)", "group": name, "posts": len(L),
                     "ratio": np.exp(fit.params["q3"]), "ratio_ci_lo": lo, "ratio_ci_hi": hi, "p": fit.pvalues["q3"]})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore")

    config = load_config(args.config)
    out = REPO_ROOT / config["output_dir"] / f"{dt.date.today().isoformat()}_{args.tag}"
    if out.exists() and not args.overwrite:
        sys.exit(f"{out} already exists; use a new --tag or pass --overwrite.")
    out.mkdir(parents=True, exist_ok=True)

    posts, li_detail, master_sha = load_master(config)
    prepared = prepare_posts(posts, li_detail, config)
    perf = performance_by_platform(prepared, config)

    descriptives(prepared, perf).to_csv(out / "descriptives.csv", index=False)
    label_check(perf).to_csv(out / "label_check.csv", index=False)
    key, changes = verdict_checks(prepared, config)
    key.to_csv(out / "verdict_checks.csv", index=False)
    changes.to_csv(out / "verdict_changes.csv", index=False)
    q3_document_test(perf, config["seed"]).to_csv(out / "q3_document_test.csv", index=False)
    count_model(prepared, config).to_csv(out / "count_model.csv", index=False)
    power(perf).to_csv(out / "power.csv", index=False)
    reach_only_cv(prepared, config).to_csv(out / "reach_only_cv.csv", index=False)
    time_split(prepared, config).to_csv(out / "time_split.csv", index=False)
    linkedin_reach(perf).to_csv(out / "linkedin_reach.csv", index=False)
    q, tests = quarters(perf)
    q.to_csv(out / "quarters.csv", index=False)
    tests.to_csv(out / "quarter_tests.csv", index=False)
    reach_drop(prepared).to_csv(out / "reach_drop.csv", index=False)

    run_info = {"tag": args.tag, "created": dt.datetime.now().isoformat(timespec="seconds"),
                "master": config["master"], "master_sha256": master_sha, "git": git_info(),
                "packages": package_versions(), "seed": config["seed"], "config": config}
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2, default=str))
    if file_sha256(REPO_ROOT / config["master"]) != master_sha:
        sys.exit("Master workbook changed during the run; results discarded.")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
