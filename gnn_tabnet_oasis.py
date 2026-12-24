"""
Hybrid GCN-TabNet on the OASIS longitudinal (OASIS-2) clinical table.

Patient-level, leakage-controlled evaluation:
  * all visits of a patient stay in one fold (StratifiedGroupKFold on Subject ID);
  * an inner patient-level validation set, taken from the training patients, drives early stopping;
  * the scaler (and the imputer, when used) is fitted on the training visits only;
  * the similarity graph is built among training visits; a validation or test visit only
    receives messages from training visits, never from other held-out visits;
  * visits of one patient are never linked to each other.

Usage: python gnn_tabnet_oasis.py oasis_longitudinal.csv out_dir [job ...]
"""
import sys, os, json, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier
from pytorch_tabnet.tab_network import TabNetEncoder, initialize_non_glu

FEATURES = ["Sex", "Age", "EDUC", "SES", "MMSE", "eTIV", "nWBV", "ASF"]
CFG = dict(lr=0.02, weight_decay=5e-4, max_epochs=300, patience=50, dropout=0.3,
           gcn_hidden=32, gcn_out=16, n_d=8, n_a=8, n_steps=2, gamma=1.3, lambda_sparse=1e-3,
           n_independent=2, n_shared=2, bn_momentum=0.3, n_splits=5, n_repeats=5, tau=0.8)


def load(path):
    d = pd.read_csv(path) if path.endswith("csv") else pd.read_pickle(path)
    d.columns = [str(c) for c in d.columns]
    d = d[d["Group"] != "Converted"].reset_index(drop=True)
    d["Sex"] = (d["M/F"] == "M").astype(float)
    d["y"] = (d["Group"] == "Demented").astype(int)
    return d


def cosine(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return a @ b.T


def build_adj(Z, subj, is_train, rule):
    """Row i lists the nodes that send messages to i. Only training visits send messages."""
    n = len(Z)
    S = cosine(Z, Z)
    ok = np.tile(is_train, (n, 1)) & (subj[:, None] != subj[None, :])
    if rule[0] == "tau":
        A = ok & (S > rule[1])
    else:
        k = rule[1]
        S2 = np.where(ok, S, -np.inf)
        idx = np.argsort(-S2, axis=1)[:, :k]
        A = np.zeros((n, n), bool)
        A[np.arange(n)[:, None], idx] = True
        A |= A.T & ok                       # symmetric among training visits
    A = A.astype(np.float32)
    tr = np.where(is_train)[0]
    sub = A[np.ix_(tr, tr)]
    stats = dict(density=float(sub.sum() / (len(tr) * (len(tr) - 1))), mean_degree=float(sub.sum(1).mean()),
                 isolated=float((sub.sum(1) == 0).mean()),
                 isolated_heldout=float((A[~is_train].sum(1) == 0).mean()))
    A = A + np.eye(n, dtype=np.float32)
    dr = A.sum(1)                            # receiver degree
    # sender degree is counted inside the training graph only
    ds = np.ones(n, np.float32); ds[tr] = sub.sum(1) + 1
    P = A / np.sqrt(dr[:, None] * ds[None, :])
    return torch.tensor(P), stats


class GCN(nn.Module):
    def __init__(s, d, c):
        super().__init__()
        s.l1, s.l2, s.p = nn.Linear(d, c["gcn_hidden"]), nn.Linear(c["gcn_hidden"], c["gcn_out"]), c["dropout"]

    def forward(s, x, P):
        h = F.dropout(F.relu(P @ s.l1(x)), s.p, s.training)
        return P @ s.l2(h)


class Net(nn.Module):
    """kind: 'gcn', 'tabnet' or 'hybrid' (late fusion of both embeddings)."""

    def __init__(s, kind, d, c):
        super().__init__()
        s.kind, dim = kind, 0
        if kind != "tabnet":
            s.gcn = GCN(d, c); dim += c["gcn_out"]
        if kind != "gcn":
            s.bn = nn.BatchNorm1d(d, momentum=0.01)
            s.tab = TabNetEncoder(d, 1, n_d=c["n_d"], n_a=c["n_a"], n_steps=c["n_steps"], gamma=c["gamma"],
                                  n_independent=c["n_independent"], n_shared=c["n_shared"],
                                  virtual_batch_size=100000, momentum=c["bn_momentum"], mask_type="sparsemax",
                                  group_attention_matrix=torch.eye(d))
            dim += c["n_d"]
        s.out = nn.Linear(dim, 1)

    def forward(s, x, P, rows=None):
        """rows: visits passed through TabNet. The GCN always sees the full (masked) graph."""
        parts, sp = [], 0.0
        if s.kind != "tabnet":
            g = s.gcn(x, P); parts.append(g if rows is None else g[rows])
        if s.kind != "gcn":
            xt = s.bn(x if rows is None else x[rows])
            steps, sp = s.tab(xt)
            parts.append(torch.stack(steps, 0).sum(0))
        s.emb = parts[0]
        return s.out(torch.cat(parts, 1)).squeeze(1), sp


def fit_net(kind, X, y, P, tr, va, seed, c=CFG, trace=False):
    torch.manual_seed(seed)
    m = Net(kind, X.shape[1], c)
    opt = torch.optim.Adam(m.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    yt = torch.tensor(y, dtype=torch.float32)
    best, state, wait, hist = np.inf, None, 0, []
    for ep in range(c["max_epochs"]):
        m.train(); opt.zero_grad()
        o, sp = m(X, P, tr)
        loss = F.binary_cross_entropy_with_logits(o, yt[tr])
        (loss + c["lambda_sparse"] * sp).backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        m.eval()
        with torch.no_grad():
            ov, _ = m(X, P)
            vl = F.binary_cross_entropy_with_logits(ov[va], yt[va]).item()
        if trace:
            hist.append((ep + 1, loss.item(), vl, float(((ov[va] > 0).numpy() == y[va]).mean())))
        if vl < best - 1e-4:
            best, wait, state = vl, 0, {k: v.clone() for k, v in m.state_dict().items()}; be = ep + 1
        else:
            wait += 1
            if wait >= c["patience"] and not trace:
                break
    m.load_state_dict(state); m.eval()
    with torch.no_grad():
        p = torch.sigmoid(m(X, P)[0]).numpy()
    return m, p, be, hist


def refit_ensemble(kind, R, y, subj, tr, va, seed, rule, n=5):
    """Sensitivity analysis: best epoch from the inner validation set, then retraining on training +
    validation patients for that many epochs; mean probability of n random initialisations."""
    def prep(fit):
        Z = StandardScaler().fit(R[fit]).transform(R).astype(np.float32)
        it = np.zeros(len(R), bool); it[fit] = True
        return torch.tensor(Z), build_adj(Z, subj, it, rule)[0]
    X, P = prep(tr); tv = np.r_[tr, va]; X2, P2 = prep(tv); yt = torch.tensor(y, dtype=torch.float32); out = []
    for i in range(n):
        be = fit_net(kind, X, y, P, tr, va, seed * 10 + i)[2]
        torch.manual_seed(seed * 10 + i); m = Net(kind, X.shape[1], CFG)
        opt = torch.optim.Adam(m.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
        for _ in range(max(be, 20)):         # at least 20 steps so that batch-norm statistics settle
            m.train(); opt.zero_grad(); o, sp = m(X2, P2, tv)
            (F.binary_cross_entropy_with_logits(o, yt[tv]) + CFG["lambda_sparse"] * sp).backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        m.eval()
        with torch.no_grad():
            out.append(torch.sigmoid(m(X2, P2)[0]).numpy())
    return np.mean(out, 0)


def run_fair(d, out):
    d = d.dropna(subset=FEATURES).reset_index(drop=True)
    y, subj, rows = d["y"].values, pd.factorize(d["Subject ID"])[0], []
    R = d[FEATURES].astype(float).values
    for rep in range(CFG["n_repeats"]):
        for k, tr, va, te in splits(d, "patient", rep):
            seed = 1000 * rep + k
            for kind in ("gcn", "tabnet", "hybrid"):
                p = refit_ensemble(kind, R, y, subj, tr, va, seed, ("tau", CFG["tau"]))
                rows.append(dict(rep=rep, fold=k, model=kind + "_refit5", **metrics(y[te], p[te])))
            sc = StandardScaler().fit(R[tr])
            for n, clf in classical(seed).items():
                p = clf.fit(sc.transform(R[tr]), y[tr]).predict_proba(sc.transform(R[te]))[:, 1]
                rows.append(dict(rep=rep, fold=k, model=n + "_trainonly", **metrics(y[te], p)))
        print("fair repeat", rep, flush=True)
    pd.DataFrame(rows).to_csv(f"{out}/fair_folds.csv", index=False)


def metrics(y, p):
    h = (p > 0.5).astype(int)
    return dict(acc=accuracy_score(y, h), prec=precision_score(y, h, zero_division=0), rec=recall_score(y, h),
                f1=f1_score(y, h), auc=roc_auc_score(y, p))


def splits(d, level, seed):
    y, g = d["y"].values, pd.factorize(d["Subject ID"])[0]
    if level == "patient":
        outer = StratifiedGroupKFold(CFG["n_splits"], shuffle=True, random_state=seed).split(y, y, g)
    else:
        outer = StratifiedKFold(CFG["n_splits"], shuffle=True, random_state=seed).split(y, y)
    for k, (tv, te) in enumerate(outer):
        if level == "patient":
            tr, va = next(StratifiedGroupKFold(5, shuffle=True, random_state=seed * 100 + k).split(tv, y[tv], g[tv]))
        else:
            tr, va = next(StratifiedKFold(5, shuffle=True, random_state=seed * 100 + k).split(tv, y[tv]))
        tr, va = tv[tr], tv[va]
        if level == "patient":
            assert not (set(g[tr]) & set(g[te]) or set(g[va]) & set(g[te]) or set(g[tr]) & set(g[va]))
        yield k, tr, va, te


def classical(seed):
    return {"LR": LogisticRegression(max_iter=2000), "SVM": SVC(probability=True, random_state=seed),
            "RF": RandomForestClassifier(500, random_state=seed, n_jobs=1),
            "XGB": XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                                 colsample_bytree=0.8, random_state=seed, n_jobs=1, eval_metric="logloss")}


def run(d, tag, out, level="patient", feats=FEATURES, impute=False, rules=(("tau", 0.8),),
        kinds=("gcn", "tabnet", "hybrid"), ml=True, masks=False, same_patient_ok=False):
    rows, preds, imp, dens = [], [], [], []
    if not impute:
        d = d.dropna(subset=feats).reset_index(drop=True)
    y, subj = d["y"].values, pd.factorize(d["Subject ID"])[0]
    if same_patient_ok:                      # visit-level protocol: patients are not tracked
        subj = np.arange(len(d))
    for rep in range(CFG["n_repeats"]):
        for k, tr, va, te in splits(d, level, rep):
            seed = 1000 * rep + k
            R = d[feats].astype(float).values
            if impute:
                R = SimpleImputer(strategy="median").fit(R[tr]).transform(R)
            Z = StandardScaler().fit(R[tr]).transform(R).astype(np.float32)
            X = torch.tensor(Z); is_tr = np.zeros(len(d), bool); is_tr[tr] = True
            res = {}
            for rule in rules:
                P, st = build_adj(Z, subj, is_tr, rule)
                rn = f"{rule[0]}={rule[1]}"
                dens.append(dict(rep=rep, fold=k, rule=rn, **st))
                for kind in kinds:
                    if kind == "tabnet" and rule != rules[0]:
                        continue
                    m, p, be, _ = fit_net(kind, X, y, P, tr, va, seed)
                    res[(kind, rn)] = p[te]
                    if masks and kind == "hybrid" and rule == ("tau", 0.8):
                        with torch.no_grad():
                            M, _ = m.tab.forward_masks(m.bn(X[te]))
                        M = M.numpy(); M = M / M.sum(1, keepdims=True)
                        imp.append(dict(rep=rep, fold=k, **dict(zip(feats, M.mean(0)))))
            if ml:
                tv = np.r_[tr, va]           # no early stopping needed: use training + validation patients
                sc = StandardScaler().fit(R[tv])
                for n, clf in classical(seed).items():
                    res[(n, "-")] = clf.fit(sc.transform(R[tv]), y[tv]).predict_proba(sc.transform(R[te]))[:, 1]
            for (n, rn), p in res.items():
                rows.append(dict(rep=rep, fold=k, model=n, rule=rn, n_test=len(te), **metrics(y[te], p)))
                preds += [dict(rep=rep, fold=k, model=n, rule=rn, i=int(i), y=int(y[i]), p=float(q)) for i, q in zip(te, p)]
        print(tag, "repeat", rep, flush=True)
    pd.DataFrame(rows).to_csv(f"{out}/{tag}_folds.csv", index=False)
    pd.DataFrame(preds).to_csv(f"{out}/{tag}_preds.csv", index=False)
    pd.DataFrame(dens).to_csv(f"{out}/{tag}_graph.csv", index=False)
    if imp:
        pd.DataFrame(imp).to_csv(f"{out}/{tag}_importance.csv", index=False)


def screen(d, out):
    """Choose learning rate, batch-norm momentum and TabNet steps on INNER VALIDATION log-loss only
    (first repeat). The setting with the lowest mean loss over the three networks is kept in CFG."""
    import itertools
    from sklearn.metrics import log_loss
    d = d.dropna(subset=FEATURES).reset_index(drop=True)
    y, subj = d["y"].values, pd.factorize(d["Subject ID"])[0]
    rows = []
    for lr, bm, ns in itertools.product((.005, .01, .02), (.02, .1, .3), (2, 3)):
        c = dict(CFG, lr=lr, bn_momentum=bm, n_steps=ns)
        L = {k: [] for k in ("gcn", "tabnet", "hybrid")}
        for k, tr, va, _ in splits(d, "patient", 0):
            R = d[FEATURES].astype(float).values
            Z = StandardScaler().fit(R[tr]).transform(R).astype(np.float32)
            it = np.zeros(len(d), bool); it[tr] = True
            P, _s = build_adj(Z, subj, it, ("tau", CFG["tau"]))
            for kind in L:
                p = fit_net(kind, torch.tensor(Z), y, P, tr, va, k, c)[1]
                L[kind].append(log_loss(y[va], p[va]))
        r = {k: np.mean(v) for k, v in L.items()}
        rows.append(dict(lr=lr, bn_momentum=bm, n_steps=ns, **r, mean=np.mean(list(r.values()))))
    pd.DataFrame(rows).to_csv(f"{out}/screen.csv", index=False)


if __name__ == "__main__":
    torch.set_num_threads(1)
    path, out, jobs = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.makedirs(out, exist_ok=True)
    d = load(path)
    J = {
        "fair": lambda: run_fair(d, out),
        "screen": lambda: screen(d, out),
        "main": lambda: run(d, "main", out, masks=True),
        "impute": lambda: run(d, "impute", out, impute=True, ml=True),
        "leak_visit": lambda: run(d, "leak_visit", out, level="visit", same_patient_ok=True),
        "leak_cdr": lambda: run(d, "leak_cdr", out, feats=FEATURES + ["CDR"]),
        "leak_both": lambda: run(d, "leak_both", out, level="visit", feats=FEATURES + ["CDR"], same_patient_ok=True),
        "graph": lambda: run(d, "graph", out, ml=False, kinds=("gcn", "hybrid"),
                             rules=[("tau", t) for t in (0.5, 0.6, 0.7, 0.8, 0.9)] + [("knn", k) for k in (5, 10, 20)]),
    }
    for j in (jobs or J):
        t = time.time(); J[j](); print(j, round(time.time() - t), "s", flush=True)
