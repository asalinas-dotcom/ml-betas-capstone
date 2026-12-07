"""The five model families. Each fit_* takes training and validation data, picks its tuning
parameters by value-weighted MSE on the validation year (grids in config.GRIDS), and returns
(predict function, chosen parameters, number of fits)."""
from __future__ import annotations

import logging
import warnings

import numpy as np

import config
from src.models.data import lm_design

log = logging.getLogger(__name__)


def vw_mse(y, yhat, w) -> float:
    return float(np.sum(w * (y - yhat) ** 2) / np.sum(w))


# ----------------------------------------------------------------------------- LM
def fit_lm(Xtr, ytr, wtr, Xva=None, yva=None, wva=None):
    """Paper: pooled OLS with DFY interactions, training sample only, value-weighted."""
    Z = lm_design(Xtr).astype(float)
    sw = np.sqrt(wtr)[:, None]
    beta = np.linalg.lstsq(Z * sw, ytr * sw[:, 0], rcond=None)[0]
    return (lambda X: lm_design(X).astype(float) @ beta), {}, 1


# ----------------------------------------------------------------------------- elastic net
def fit_enet(Xtr, ytr, wtr, Xva, yva, wva, grid=None):
    from sklearn.linear_model import ElasticNet, Ridge
    g = grid or config.GRIDS["enet"]
    best, n, n_warn = (np.inf, None, None), 0, 0
    for l1 in g["l1_ratio"]:
        for a in sorted(g["alpha"], reverse=True):
            if l1 == 0.0:
                m = Ridge(alpha=a * len(ytr))      # ridge: same penalty scale as ElasticNet with l1_ratio = 0
            else:
                m = ElasticNet(alpha=a, l1_ratio=l1, max_iter=5000, tol=1e-4)
            with warnings.catch_warnings(record=True) as caught:   # count solver warnings, never hide them
                warnings.simplefilter("always")
                m.fit(Xtr, ytr, sample_weight=wtr * len(wtr))
            n_warn += sum("converge" in str(c.message).lower() for c in caught)
            n += 1
            e = vw_mse(yva, m.predict(Xva), wva)
            if e < best[0]:
                best = (e, m, {"alpha": a, "l1_ratio": l1})
    if n_warn:
        log.warning("elastic net: %d of %d fits did not fully converge", n_warn, n)
    return best[1].predict, {**best[2], "convergence_warnings": n_warn}, n


# ----------------------------------------------------------------------------- random forest
def fit_rf(Xtr, ytr, wtr, Xva, yva, wva, grid=None, n_jobs=None):
    """500 trees per (depth, features) point; validation error read at several tree counts from the
    same forest (a forest of B trees is the first B trees of a bigger one)."""
    from sklearn.ensemble import RandomForestRegressor
    g = grid or config.GRIDS["rf"]
    best, n = (np.inf, None, None), 0
    for depth in g["max_depth"]:
        for mf in g["max_features"]:
            m = RandomForestRegressor(n_estimators=g["n_estimators"], max_depth=depth,
                                      max_features=min(mf, Xtr.shape[1]), n_jobs=n_jobs or config.N_JOBS,
                                      random_state=0)
            m.fit(Xtr, ytr, sample_weight=wtr)
            n += 1
            per_tree = np.column_stack([t.predict(Xva) for t in m.estimators_])
            cum = np.cumsum(per_tree, axis=1) / np.arange(1, per_tree.shape[1] + 1)
            for B in g["eval_trees"]:
                if B > per_tree.shape[1]:
                    continue
                e = vw_mse(yva, cum[:, B - 1], wva)
                if e < best[0]:
                    best = (e, (m, B), {"max_depth": depth, "max_features": mf, "n_trees": B})
    m, B = best[1]
    trees = m.estimators_[:B]
    return (lambda X: np.mean([t.predict(X) for t in trees], axis=0)), best[2], n


# ----------------------------------------------------------------------------- boosted trees
def fit_gbrt(Xtr, ytr, wtr, Xva, yva, wva, grid=None):
    """CHOICE (agreed): histogram gradient boosting; number of trees chosen on validation."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    g = grid or config.GRIDS["gbrt"]
    best, n = (np.inf, None, None), 0
    for depth in g["max_depth"]:
        for lr in g["learning_rate"]:
            m = HistGradientBoostingRegressor(max_depth=depth, max_leaf_nodes=None, learning_rate=lr,
                                              max_iter=g["max_iter"], early_stopping=False, random_state=0)
            m.fit(Xtr, ytr, sample_weight=wtr)
            n += 1
            for B, yhat in enumerate(m.staged_predict(Xva), start=1):
                e = vw_mse(yva, yhat, wva)
                if e < best[0]:
                    best = (e, (m, B), {"max_depth": depth, "learning_rate": lr, "n_trees": B})
    m, B = best[1]

    def predict(X):
        for b, yhat in enumerate(m.staged_predict(X), start=1):
            if b == B:
                return yhat
    return predict, best[2], n


# ----------------------------------------------------------------------------- neural networks
def _train_nn(arch, Xtr, ytr, wtr, Xva, yva, wva, l1, lr, seed):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    np.random.seed(seed)
    p = config.NN_TRAIN
    layers, d = [nn.Dropout(p["dropout"])], Xtr.shape[1]
    for h in arch:
        layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, 1))
    net = nn.Sequential(*layers)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=p["lr_factor"], patience=p["lr_patience"])
    # CHOICE: train on the standardised target (weighted mean 0, std 1) and convert back; the network is
    # the same, but it no longer spends its first epochs learning that betas average about 1
    mu = float(np.average(ytr, weights=wtr))
    sd = float(np.sqrt(np.average((ytr - mu) ** 2, weights=wtr))) or 1.0
    Xt, yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor((ytr - mu) / sd, dtype=torch.float32)
    wt = torch.tensor(wtr / wtr.mean(), dtype=torch.float32)
    Xv = torch.tensor(Xva, dtype=torch.float32)
    weights = [m.weight for m in net if isinstance(m, nn.Linear)]
    best, best_state, wait = np.inf, None, 0
    for epoch in range(p["epochs"]):
        net.train()
        perm = torch.randperm(len(yt))
        for i in range(0, len(yt), p["batch"]):
            b = perm[i:i + p["batch"]]
            if len(b) < 2:
                continue
            opt.zero_grad()
            loss = (wt[b] * (net(Xt[b]).squeeze(1) - yt[b]) ** 2).mean()
            loss = loss + l1 * sum(w.abs().sum() for w in weights)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            e = vw_mse(yva, net(Xv).squeeze(1).numpy() * sd + mu, wva)
        sched.step(e)
        if e < best - 1e-7:
            best, best_state, wait = e, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= p["patience"]:
                break
    net.load_state_dict(best_state)
    net.eval()

    def predict(X):
        with torch.no_grad():
            return net(torch.tensor(X, dtype=torch.float32)).squeeze(1).numpy() * sd + mu
    return predict, best


def fit_nn(Xtr, ytr, wtr, Xva, yva, wva, arch=(32,), grid=None, seeds=None):
    """Tune (L1, learning rate) with one seed, then average seeds_n networks at the chosen point."""
    g = grid or config.GRIDS["nn"]
    best, n = (np.inf, None), 0
    for l1 in g["l1"]:
        for lr in g["lr"]:
            _, e = _train_nn(arch, Xtr, ytr, wtr, Xva, yva, wva, l1, lr, seed=0)
            n += 1
            if e < best[0]:
                best = (e, {"l1": l1, "lr": lr})
    k = seeds or config.NN_TRAIN["seeds"]
    nets = [_train_nn(arch, Xtr, ytr, wtr, Xva, yva, wva, best[1]["l1"], best[1]["lr"], seed=s)[0]
            for s in range(k)]
    n += k
    return (lambda X: np.mean([f(X) for f in nets], axis=0)), {**best[1], "seeds": k}, n


def get(name: str):
    if name == "lm":
        return fit_lm
    if name == "enet":
        return fit_enet
    if name == "rf":
        return fit_rf
    if name == "gbrt":
        return fit_gbrt
    if name in config.NN_ARCH:
        arch = tuple(config.NN_ARCH[name])
        return lambda *a, **k: fit_nn(*a, arch=arch, **k)
    raise KeyError(name)
