"""Tables, corrected resampled t-tests and pooled confusion matrix from the fold files."""
import sys, numpy as np, pandas as pd
from scipy import stats
R = sys.argv[1]; M = ["acc", "prec", "rec", "f1", "auc"]
def tab(t, by="model"):
    d = pd.read_csv(f"{R}/{t}_folds.csv")
    m, s = d.groupby(by)[M].mean() * 100, d.groupby(by)[M].std() * 100
    return m.round(1).astype(str) + " ± " + s.round(1).astype(str)
for t in ("main", "leak_cdr", "leak_visit", "leak_both", "impute"):
    print("\n##", t); print(tab(t).to_string())
print("\n## graph"); print(tab("graph", ["model", "rule"]).to_string())
print(pd.read_csv(f"{R}/graph_graph.csv").groupby("rule")[["density", "mean_degree", "isolated", "isolated_heldout"]].agg(["mean"]).round(4).to_string())
d = pd.read_csv(f"{R}/main_folds.csv").sort_values(["rep", "fold"]); d["ratio"] = 0
print("\n## Nadeau-Bengio corrected t-test, hybrid minus other (points); Holm over comparators")
for m in ("acc", "f1", "auc"):
    p = d.pivot_table(index=["rep", "fold"], columns="model", values=m)
    o = [c for c in p if c != "hybrid"]; out = []
    for c in o:
        x = (p["hybrid"] - p[c]).values; n = len(x); r = 0.25       # n_test/n_train for 5 folds
        se = np.sqrt((1 / n + r) * x.var(ddof=1)); t = x.mean() / se
        q = stats.t.ppf(.975, n - 1); out.append([c, x.mean()*100, (x.mean()-q*se)*100, (x.mean()+q*se)*100, 2*stats.t.sf(abs(t), n-1)])
    out = pd.DataFrame(out, columns=["vs", "diff", "lo", "hi", "p"]).sort_values("p")
    out["holm"] = np.minimum(1, np.maximum.accumulate(out.p.values * np.arange(len(out), 0, -1)))
    print(m); print(out.round(3).to_string(index=False))
P = pd.read_csv(f"{R}/main_preds.csv"); h = P[(P.model == "hybrid")]
for r, g in h.groupby("rep"):
    print("rep", r, "TN FP FN TP", *[int(((g.y == a) & ((g.p > .5) == b)).sum()) for a, b in ((0, 0), (0, 1), (1, 0), (1, 1))])
I = pd.read_csv(f"{R}/main_importance.csv").drop(columns=["rep", "fold"]); print((I.agg(["mean", "std"]).T * 100).round(1).sort_values("mean", ascending=False))
print("MMSE ranked first in", (I.idxmax(axis=1) == "MMSE").sum(), "of", len(I)); print(I.idxmax(axis=1).value_counts())
