"""
Standalone AI versus radiologists for breast cancer detection on mammography:
comparative diagnostic accuracy meta-analysis.

Reproduces the pooled estimates in Tables 4 and 5, the sensitivity analyses in
Supplementary Table S6, and the Deeks' test reported in the Results, from the
single extraction dataset in data/extraction_dataset.csv.

Usage (from the repository root):
    python code/analysis.py

Outputs are written to results/.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "extraction_dataset.csv"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load the paired 2x2 data
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA, encoding="utf-8-sig")
D = {}  # pair_id -> {"AI": (tp, fp, fn, tn), "Radiologist": (tp, fp, fn, tn), "ma": ...}
for _, r in df.iterrows():
    for pid in str(r["pair_id"]).split(";"):
        d = D.setdefault(pid, {"ma": r["meta_analysis"], "study": r["study"], "unit": r["unit"]})
        d[r["reader"]] = tuple(int(r[c]) for c in ("tp", "fp", "fn", "tn"))

# Analysis sets (see Methods: threshold rule; Kuhl 2024 contributes a different
# operating point to each comparison; Koch 2023 sensitivity only; Salim 2020
# sensitivity only, AI-2 primary)
A_acc = ["Kuhl_specmatch", "Romero", "Frazer", "Schaffter_KPW", "Schaffter_KI", "Larsen", "Marinovich", "Kwon"]
A_sens = ["Kuhl_specmatch", "Frazer", "Larsen", "Marinovich", "Kwon"]
A_spec = ["Kuhl_sensmatch", "Romero", "Frazer", "Schaffter_KPW", "Schaffter_KI", "Larsen", "Marinovich", "Kwon"]
B_acc = ["Kim", "Aljondi", "Lee", "Chen", "Hamid", "Salim"]
B_sens = ["Kim", "Aljondi", "Koch", "Lee", "Chen", "Hamid", "Salim"]
B_spec = ["Kim", "Aljondi", "Lee", "Chen", "Hamid"]


# ---------------------------------------------------------------------------
# 2. Estimators
# ---------------------------------------------------------------------------
def expit(x):
    return 1 / (1 + np.exp(-x))


def wilson(x, n, z=1.959964):
    p = x / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def logratio(a_x, a_n, r_x, r_n):
    """Log ratio of two proportions (AI / radiologist) with independence variance;
    0.5 continuity correction where a cell is zero or a proportion is 1."""
    a_x, r_x = float(a_x), float(r_x)
    if a_x == a_n or r_x == r_n or a_x == 0 or r_x == 0:
        a_x += 0.5; r_x += 0.5; a_n += 1; r_n += 1
    pa, pr = a_x / a_n, r_x / r_n
    return np.log(pa / pr), (1 - pa) / a_x + (1 - pr) / r_x


def sens_y(s):
    a, r = D[s]["AI"], D[s]["Radiologist"]
    return logratio(a[0], a[0] + a[2], r[0], r[0] + r[2])


def spec_y(s):
    a, r = D[s]["AI"], D[s]["Radiologist"]
    return logratio(a[3], a[3] + a[1], r[3], r[3] + r[1])


def pool_hk(names, fn):
    """DerSimonian-Laird random effects with the modified Hartung-Knapp-Sidik-Jonkman
    CI (scaling factor truncated at 1); prediction interval on t(k-2) where k >= 3."""
    yv = [fn(n) for n in names]
    y = np.array([a for a, _ in yv]); v = np.array([b for _, b in yv])
    k = len(y); w = 1 / v
    muf = np.sum(w * y) / np.sum(w)
    Q = np.sum(w * (y - muf) ** 2)
    c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (Q - (k - 1)) / c)
    ws = 1 / (v + tau2)
    mu = np.sum(ws * y) / np.sum(ws)
    q = max(1.0, np.sum(ws * (y - mu) ** 2) / (k - 1))
    se = np.sqrt(q / np.sum(ws))
    t = stats.t.ppf(0.975, k - 1)
    p = 2 * stats.t.sf(abs(mu / se), k - 1)
    I2 = max(0.0, (Q - (k - 1)) / Q) * 100 if Q > 0 else 0.0
    if k >= 3:
        tp = stats.t.ppf(0.975, k - 2); s = np.sqrt(tau2 + se ** 2)
        pi = (np.exp(mu - tp * s), np.exp(mu + tp * s))
    else:
        pi = (np.nan, np.nan)
    return dict(k=k, est=np.exp(mu), lo=np.exp(mu - t * se), hi=np.exp(mu + t * se),
                p=p, I2=I2, tau2=tau2, pi_lo=pi[0], pi_hi=pi[1])


def logit_v(x, n):
    if x == 0 or x == n:
        x += 0.5; n += 1
    p = x / n
    return np.log(p / (1 - p)), 1 / x + 1 / (n - x)


def bivariate(names, reader):
    """Reitsma bivariate random-effects model (ML, unstructured between-study
    covariance, normal approximation within studies)."""
    ys, S = [], []
    for n in names:
        tp, fp, fn_, tn = D[n][reader]
        a, va = logit_v(tp, tp + fn_); b, vb = logit_v(tn, tn + fp)
        ys.append([a, b]); S.append(np.diag([va, vb]))
    ys = np.array(ys)

    def nll(th):
        m = th[:2]; t1, t2 = np.exp(th[2]), np.exp(th[3]); r = np.tanh(th[4])
        Sig = np.array([[t1 ** 2, r * t1 * t2], [r * t1 * t2, t2 ** 2]])
        L = 0.0
        for y, s in zip(ys, S):
            V = Sig + s; d = y - m
            L += 0.5 * (np.log(np.linalg.det(V)) + d @ np.linalg.solve(V, d))
        return L

    th = optimize.minimize(nll, np.r_[ys.mean(0), np.log(ys.std(0) + 0.1), 0], method="Nelder-Mead",
                           options=dict(maxiter=20000, xatol=1e-8, fatol=1e-10)).x
    m = th[:2]; t1, t2 = np.exp(th[2]), np.exp(th[3]); r = np.tanh(th[4])
    Sig = np.array([[t1 ** 2, r * t1 * t2], [r * t1 * t2, t2 ** 2]])
    C = np.linalg.inv(sum(np.linalg.inv(Sig + s) for s in S)); se = np.sqrt(np.diag(C))
    est = {lab: (expit(m[j]), expit(m[j] - 1.96 * se[j]), expit(m[j] + 1.96 * se[j]))
           for j, lab in enumerate(["sens", "spec"])}
    return est, dict(tau2_sens=t1 ** 2, tau2_spec=t2 ** 2, rho=r)


def univariate_pi(names, reader, meas):
    """Univariate DL random-effects model on the logit scale: 95% prediction interval and I2."""
    y, v = [], []
    for n in names:
        tp, fp, fn_, tn = D[n][reader]
        a, va = logit_v(tp, tp + fn_) if meas == "sens" else logit_v(tn, tn + fp)
        y.append(a); v.append(va)
    y, v = np.array(y), np.array(v); k = len(y); w = 1 / v
    muf = np.sum(w * y) / np.sum(w); Q = np.sum(w * (y - muf) ** 2)
    c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (Q - (k - 1)) / c); ws = 1 / (v + tau2); mu = np.sum(ws * y) / np.sum(ws)
    se = np.sqrt(max(1.0, np.sum(ws * (y - mu) ** 2) / (k - 1)) / np.sum(ws))
    s = np.sqrt(tau2 + se ** 2); tp_ = stats.t.ppf(0.975, k - 2)
    I2 = max(0.0, (Q - (k - 1)) / Q) * 100 if Q > 0 else 0.0
    return expit(mu - tp_ * s), expit(mu + tp_ * s), I2


def deeks(names, reader):
    """Deeks' funnel plot asymmetry test: lnDOR on 1/sqrt(ESS), weighted by ESS."""
    X, Y, W = [], [], []
    for n in names:
        tp, fp, fn_, tn = D[n][reader]
        if 0 in (tp, fp, fn_, tn):
            tp, fp, fn_, tn = [c + 0.5 for c in (tp, fp, fn_, tn)]
        n1, n0 = tp + fn_, fp + tn
        ess = 4 * n1 * n0 / (n1 + n0)
        Y.append(np.log(tp * tn / (fp * fn_))); X.append(1 / np.sqrt(ess)); W.append(ess)
    Xm = np.column_stack([np.ones(len(X)), X]); Wm = np.diag(W); Y = np.asarray(Y)
    XtW = Xm.T @ Wm; b = np.linalg.solve(XtW @ Xm, XtW @ Y); res = Y - Xm @ b
    df_ = len(Y) - 2; s2 = (res @ Wm @ res) / df_; cov = s2 * np.linalg.inv(XtW @ Xm)
    return 2 * stats.t.sf(abs(b[1] / np.sqrt(cov[1, 1])), df_)


# ---------------------------------------------------------------------------
# 3. Study-level estimates
# ---------------------------------------------------------------------------
rows = []
for pid, d in D.items():
    if "AI" not in d or "Radiologist" not in d:
        continue
    a, r = d["AI"], d["Radiologist"]
    rows.append(dict(pair_id=pid, study=d["study"], meta_analysis=d["ma"], unit=d["unit"],
                     ai_sens=wilson(a[0], a[0] + a[2])[0], rad_sens=wilson(r[0], r[0] + r[2])[0],
                     ai_spec=wilson(a[3], a[3] + a[1])[0], rad_spec=wilson(r[3], r[3] + r[1])[0],
                     sens_ratio=np.exp(sens_y(pid)[0]), spec_ratio=np.exp(spec_y(pid)[0])))
pd.DataFrame(rows).round(4).to_csv(OUT / "study_level_estimates.csv", index=False)

# ---------------------------------------------------------------------------
# 4. Pooled accuracy by reader (bivariate) and ratios (Tables 4 and 5)
# ---------------------------------------------------------------------------
acc = []
for lab, names in [("A", A_acc), ("B", B_acc)]:
    for reader in ["AI", "Radiologist"]:
        est, vc = bivariate(names, reader)
        for m in ["sens", "spec"]:
            lo, hi, I2 = univariate_pi(names, reader, m)
            acc.append(dict(meta_analysis=lab, reader=reader, measure=m, k=len(names),
                            estimate=est[m][0], ci_lo=est[m][1], ci_hi=est[m][2], pi_lo=lo, pi_hi=hi,
                            I2=I2, tau2=vc["tau2_" + m], rho=vc["rho"]))
acc = pd.DataFrame(acc)
acc.round(4).to_csv(OUT / "pooled_accuracy_by_reader.csv", index=False)

analyses = [
    ("A", "Ratio of sensitivities, AI / radiologist", A_sens, sens_y),
    ("A", "Ratio of specificities, AI / radiologist", A_spec, spec_y),
    ("B", "Ratio of sensitivities, AI / radiologist", B_sens, sens_y),
    ("B", "Ratio of specificities, AI / radiologist", B_spec, spec_y),
    # sensitivity analyses (Supplementary Table S6)
    ("A", "Specificity ratio, excluding the DREAM challenge algorithm", [s for s in A_spec if not s.startswith("Schaffter")], spec_y),
    ("A", "Sensitivity ratio, excluding double-reading comparator", [s for s in A_sens if s != "Larsen"], sens_y),
    ("A", "Specificity ratio, excluding double-reading comparator", [s for s in A_spec if s != "Larsen"], spec_y),
    ("A", "Sensitivity ratio, excluding summary-reader pseudo-counts", [s for s in A_sens if s not in ("Frazer", "Marinovich")], sens_y),
    ("A", "Specificity ratio, excluding summary-reader pseudo-counts", [s for s in A_spec if s not in ("Frazer", "Marinovich")], spec_y),
    ("A", "Sensitivity ratio, excluding Kuhl 2024 (two operating points)", [s for s in A_sens if s != "Kuhl_specmatch"], sens_y),
    ("A", "Specificity ratio, excluding Kuhl 2024 (two operating points)", [s for s in A_spec if s != "Kuhl_sensmatch"], spec_y),
    ("A", "Sensitivity ratio, examination-level cohorts only", ["Kuhl_specmatch", "Larsen"], sens_y),
    ("A", "Sensitivity ratio, episode-level and woman-level cohorts", ["Frazer", "Marinovich", "Kwon"], sens_y),
    ("A", "Specificity ratio, examination-level cohorts only", ["Kuhl_sensmatch", "Romero", "Larsen"], spec_y),
    ("A", "Specificity ratio, woman-level cohorts only", ["Schaffter_KPW", "Schaffter_KI", "Marinovich", "Kwon"], spec_y),
    ("B", "Sensitivity ratio, excluding Lee 2022 (possible overlap)", [s for s in B_sens if s != "Lee"], sens_y),
    ("B", "Specificity ratio, excluding Lee 2022 (possible overlap)", [s for s in B_spec if s != "Lee"], spec_y),
    ("B", "Sensitivity ratio, excluding Kim 2020 (possible overlap)", [s for s in B_sens if s != "Kim"], sens_y),
    ("B", "Specificity ratio, excluding Kim 2020 (possible overlap)", [s for s in B_spec if s != "Kim"], spec_y),
    ("B", "Sensitivity ratio, excluding breast-level study (Chen 2023)", [s for s in B_sens if s != "Chen"], sens_y),
    ("B", "Specificity ratio, excluding breast-level study (Chen 2023)", [s for s in B_spec if s != "Chen"], spec_y),
    ("B", "Sensitivity ratio, excluding reader-panel pseudo-counts", [s for s in B_sens if s not in ("Kim", "Lee", "Chen")], sens_y),
    ("B", "Sensitivity ratio, best-performing algorithm in Salim 2020", [s for s in B_sens if s != "Salim"] + ["Salim_AI1"], sens_y),
]
rat = []
for ma, lab, names, fn in analyses:
    r = pool_hk(names, fn)
    rat.append(dict(meta_analysis=ma, analysis=lab, k=r["k"], estimate=r["est"], ci_lo=r["lo"], ci_hi=r["hi"],
                    pi_lo=r["pi_lo"], pi_hi=r["pi_hi"], p=r["p"], I2=r["I2"], tau2=r["tau2"]))
rat = pd.DataFrame(rat)
rat.round(4).to_csv(OUT / "ratio_analyses.csv", index=False)

# Prospective screen-positive cohort (Dembrower 2023): ratios from counts, not pooled
a, r = D["Dembrower"]["AI"], D["Dembrower"]["Radiologist"]
dem = dict(sens_ratio=(a[0] / (a[0] + a[2])) / (r[0] / (r[0] + r[2])),
           spec_ratio=(a[3] / (a[3] + a[1])) / (r[3] / (r[3] + r[1])),
           fp_ratio=(a[1] / (a[1] + a[3])) / (r[1] / (r[1] + r[3])))

# Deeks' test across the 14 cohorts with complete 2x2 data (exploratory)
deeks_set = A_acc + B_acc
deeks_p = {reader: deeks(deeks_set, reader) for reader in ["AI", "Radiologist"]}

# ---------------------------------------------------------------------------
# 5. Summary and check against the published values
# ---------------------------------------------------------------------------
published = {
    ("A", "Ratio of sensitivities, AI / radiologist"): (1.02, 0.93, 1.11),
    ("A", "Ratio of specificities, AI / radiologist"): (0.93, 0.82, 1.06),
    ("B", "Ratio of sensitivities, AI / radiologist"): (1.04, 0.90, 1.20),
    ("B", "Ratio of specificities, AI / radiologist"): (1.11, 0.84, 1.48),
}
lines = ["Pooled accuracy by reader (bivariate model)"]
for _, x in acc.iterrows():
    lines.append(f"  {x.meta_analysis} {x.reader:<11} {x.measure}: {x.estimate:.2f} ({x.ci_lo:.2f} to {x.ci_hi:.2f}); "
                 f"PI {x.pi_lo:.2f} to {x.pi_hi:.2f}; I2 {x.I2:.0f}%; rho {x.rho:.2f}")
lines.append("\nRatios of AI to radiologist accuracy")
ok = True
for _, x in rat.iterrows():
    got = (round(x.estimate, 2), round(x.ci_lo, 2), round(x.ci_hi, 2))
    tag = ""
    if (x.meta_analysis, x.analysis) in published:
        match = got == published[(x.meta_analysis, x.analysis)]
        ok &= match
        tag = "  [matches manuscript]" if match else f"  [DIFFERS from manuscript {published[(x.meta_analysis, x.analysis)]}]"
    lines.append(f"  {x.meta_analysis} {x.analysis}: {got[0]:.2f} ({got[1]:.2f} to {got[2]:.2f}), k={x.k}{tag}")
lines.append(f"\nDembrower 2023 (not pooled): sensitivity ratio {dem['sens_ratio']:.2f}, specificity ratio "
             f"{dem['spec_ratio']:.2f}, false-positive ratio {dem['fp_ratio']:.2f}")
lines.append(f"Deeks' test (14 cohorts): AI p={deeks_p['AI']:.2f}, radiologists p={deeks_p['Radiologist']:.2f}")
lines.append("\nAll main estimates match the manuscript." if ok else "\nWARNING: some estimates differ from the manuscript.")
summary = "\n".join(lines)
(OUT / "summary.txt").write_text(summary, encoding="utf-8")
print(summary)
