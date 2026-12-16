"""ERA5 PINN: physics-informed wind-profile model conditioned on the atmospheric state (experiment E2).

Network (NumPy, tanh MLP, Adam, mini-batches):  [standardised profile features, s] -> (o1, o2),  s = ln(z/100 m)
Output with HARD anchor at 100 m:     r_par = 1 + s * o1 ,   r_perp = s * o2
  -> exactly the ERA5 100 m wind at z = 100 m; free to be < 1 aloft (negative shear) and to veer/back.
Soft physics losses (collocation at real training profiles, random heights; derivatives by central differences
in t = ln z, step 0.05):
  L_sl   surface layer (20 m <= z <= min(0.1*BLH, 80 m)): neutral similarity, d^2 r_par / dt^2 = 0
  L_ml   convective mixed layer (unstable: dtheta/dz < 0, BLH > 300 m; 0.2 BLH <= z <= 0.8 BLH):
         momentum well mixed, d r / dt = 0 (both components)
  L_gnd  no-slip at the roughness length z0 (ERA5 forecast surface roughness): r(z0) = 0
  L_real |r_par| <= 3 (realisability)
Total: L = L_data + lam_sl L_sl + lam_ml L_ml + lam_gnd L_gnd + lam_real L_real + wd ||W||^2
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np

from awe_atlas.utils.configuration import output_dir
from awe_atlas.utils.provenance import code_version, utcnow_iso


@dataclass
class Config:
    hidden: int = 64
    epochs: int = 30
    batch: int = 4096
    lr: float = 2e-3
    lam_sl: float = 0.02
    lam_ml: float = 0.05
    lam_gnd: float = 0.01
    lam_real: float = 1.0
    weight_decay: float = 1e-6
    n_colloc: int = 2048
    seed: int = 0


class MLP:
    def __init__(self, n_in, hidden, n_out, seed):
        rng = np.random.default_rng(seed)
        g = lambda a, b: rng.normal(0, np.sqrt(2.0 / (a + b)), (a, b))  # noqa: E731
        self.p = {"W1": g(n_in, hidden), "b1": np.zeros(hidden), "W2": g(hidden, hidden), "b2": np.zeros(hidden),
                  "W3": g(hidden, n_out) * 0.1, "b3": np.zeros(n_out)}

    def forward(self, X):
        a1 = np.tanh(X @ self.p["W1"] + self.p["b1"])
        a2 = np.tanh(a1 @ self.p["W2"] + self.p["b2"])
        return a2 @ self.p["W3"] + self.p["b3"], (X, a1, a2)

    def backward(self, cache, g):
        X, a1, a2 = cache
        p, out = self.p, {}
        out["W3"], out["b3"] = a2.T @ g, g.sum(0)
        d2 = (g @ p["W3"].T) * (1 - a2 ** 2)
        out["W2"], out["b2"] = a1.T @ d2, d2.sum(0)
        d1 = (d2 @ p["W2"].T) * (1 - a1 ** 2)
        out["W1"], out["b1"] = X.T @ d1, d1.sum(0)
        return out


class ERA5ProfilePINN:
    def __init__(self, cfg: Config | None = None, n_features: int = 11):
        self.cfg = cfg or Config()
        self.net = MLP(n_features + 1, self.cfg.hidden, 2, self.cfg.seed)
        self.mu = np.zeros(n_features)
        self.sd = np.ones(n_features)
        self.history: list[dict] = []
        self.meta: dict = {}

    # ---------------------------------------------------------------- core
    def _X(self, Fz, s):
        return np.column_stack([(Fz - self.mu) / self.sd, s])

    def _out(self, X):
        o, cache = self.net.forward(X)
        s = X[:, -1]
        return 1.0 + s * o[:, 0], s * o[:, 1], cache

    def predict(self, F, z):
        """F: (n, n_features) raw features; z: (n,) heights [m]. Returns (r_par, r_perp)."""
        rp, rq, _ = self._out(self._X(np.asarray(F, float), np.log(np.asarray(z, float) / 100.0)))
        return rp, rq

    def _backprop_out(self, cache, X, g_rp, g_rq):
        s = X[:, -1]
        return self.net.backward(cache, np.column_stack([g_rp * s, g_rq * s]))

    # ---------------------------------------------------------------- training
    def fit(self, S: dict, train_mask: np.ndarray, val_mask: np.ndarray | None = None, verbose=True):
        c = self.cfg
        rng = np.random.default_rng(c.seed)
        F = S["F"]
        self.mu = np.nanmean(F[train_mask], 0)
        self.sd = np.nanstd(F[train_mask], 0) + 1e-6
        rows = np.where(train_mask[S["row_prof"]])[0]
        prof_tr = np.where(train_mask)[0]
        m = {k: np.zeros_like(v) for k, v in self.net.p.items()}
        v2 = {k: np.zeros_like(v) for k, v in self.net.p.items()}
        step = 0
        dt = 0.05
        n_steps = c.epochs * int(np.ceil(len(rows) / c.batch))
        # weight rows by (U100 / mean U100)^2 so the loss measures error in wind speed (m/s), not in ratio
        w_all = S["s100"] ** 2
        w_all = w_all / np.mean(w_all[prof_tr])
        best_val, best_p = np.inf, None
        for ep in range(c.epochs):
            rng.shuffle(rows)
            for b0 in range(0, len(rows), c.batch):
                rb = rows[b0:b0 + c.batch]
                g = {k: np.zeros_like(v) for k, v in self.net.p.items()}

                def acc(gg):
                    for k in g:
                        g[k] += gg[k]
                # --- data
                P = S["row_prof"][rb]
                X = self._X(F[P], np.log(S["row_h"][rb] / 100.0))
                rp, rq, cache = self._out(X)
                ep_, eq_ = rp - S["row_rpar"][rb], rq - S["row_rperp"][rb]
                n = len(rb)
                hb = S["row_h"][rb]
                w = w_all[P] * np.where((hb >= 120) & (hb <= 600), 3.0, 1.0)  # emphasise the kite band
                L_data = float(np.mean(w * (ep_ ** 2 + eq_ ** 2)))
                acc(self._backprop_out(cache, X, 2 * w * ep_ / n, 2 * w * eq_ / n))
                # --- collocation profiles
                cp = rng.choice(prof_tr, c.n_colloc)
                Fc, blh, dth, z0 = F[cp], S["blh"][cp], S["dthdz"][cp], np.maximum(S["fsr"][cp], 1e-3)
                logs = {}
                # surface layer
                zsl = np.exp(rng.uniform(np.log(20), np.log(80), c.n_colloc))
                msl = zsl <= np.maximum(0.1 * blh, 20.0)
                logs["L_sl"] = self._curv_loss(Fc, zsl, msl, dt, c.lam_sl, acc, second=True, comps=(0,))
                # mixed layer
                unstable = (dth < 0) & (blh > 300)
                zml = np.exp(rng.uniform(np.log(0.2), np.log(0.8), c.n_colloc)) * blh
                logs["L_ml"] = self._curv_loss(Fc, zml, unstable & (zml > 20), dt, c.lam_ml, acc, second=False, comps=(0, 1))
                # ground and realisability
                Xg = self._X(Fc, np.log(z0 / 100.0))
                rpg, rqg, cg = self._out(Xg)
                logs["L_gnd"] = float(np.mean(rpg ** 2 + rqg ** 2))
                acc(self._backprop_out(cg, Xg, c.lam_gnd * 2 * rpg / len(rpg), c.lam_gnd * 2 * rqg / len(rqg)))
                zr = np.exp(rng.uniform(np.log(10), np.log(1500), c.n_colloc))
                Xr = self._X(Fc, np.log(zr / 100.0))
                rpr, rqr, cr = self._out(Xr)
                ex = np.maximum(np.abs(rpr) - 3.0, 0.0)
                logs["L_real"] = float(np.mean(ex ** 2))
                acc(self._backprop_out(cr, Xr, c.lam_real * 2 * ex * np.sign(rpr) / len(ex), np.zeros_like(rqr)))
                for k in ("W1", "W2", "W3"):
                    g[k] += 2 * c.weight_decay * self.net.p[k]
                step += 1
                lr = c.lr * 0.5 * (1 + np.cos(np.pi * min(step / n_steps, 1.0)))  # cosine decay
                for k in self.net.p:
                    m[k] = 0.9 * m[k] + 0.1 * g[k]
                    v2[k] = 0.999 * v2[k] + 0.001 * g[k] ** 2
                    self.net.p[k] -= lr * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v2[k] / (1 - 0.999 ** step)) + 1e-8)
            rec = {"epoch": ep + 1, "L_data": L_data, **logs}
            if val_mask is not None and val_mask.any():
                rec["val_rmse_ms"] = evaluate_rows(S, val_mask, self.predict, (150, 500))["rmse_ms"]  # select on the kite band
                if rec["val_rmse_ms"] < best_val:
                    best_val, best_p = rec["val_rmse_ms"], {k: v.copy() for k, v in self.net.p.items()}
            self.history.append(rec)
            if verbose:
                print({k: round(v, 5) if isinstance(v, float) else v for k, v in rec.items()})
        if best_p is not None:  # keep the epoch with the best validation error (early stopping)
            self.net.p = best_p
            self.meta["best_val_rmse_ms"] = float(best_val)
        self.meta.update(trained_utc=utcnow_iso(), config=asdict(c), code_version=code_version(),
                         feature_names=S["feature_names"], n_train_rows=int(len(rows)))
        return self

    def _curv_loss(self, Fc, z, mask, dt, lam, acc, second, comps):
        if lam <= 0 or not mask.any():
            return 0.0
        Fm, zm = Fc[mask], z[mask]
        t = np.log(zm / 100.0)
        outs = [(self._out(self._X(Fm, t + d)), t + d) for d in (-dt, 0.0, dt)]
        n = len(zm)
        total = 0.0
        coefs = (1.0, -2.0, 1.0) if second else (-0.5, 0.0, 0.5)
        div = dt ** 2 if second else dt
        for comp in comps:
            vals = [o[0][comp] for o in outs]
            R = sum(cf * vv for cf, vv in zip(coefs, vals)) / div
            total += float(np.mean(R ** 2))
            gR = lam * 2 * R / n / div
            for cf, ((rp, rq, cache), tt) in zip(coefs, outs):
                if cf == 0.0:
                    continue
                X = np.column_stack([(Fm - self.mu) / self.sd, tt])
                gp = cf * gR if comp == 0 else np.zeros(n)
                gq = cf * gR if comp == 1 else np.zeros(n)
                acc(self._backprop_out(cache, X, gp, gq))
        return total

    # ---------------------------------------------------------------- persistence
    def save(self, name="era5_pinn", extra=None):
        d = output_dir() / "era5_pinn"
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / f"{name}.npz", mu=self.mu, sd=self.sd, **self.net.p)
        (d / f"{name}.json").write_text(json.dumps({**self.meta, **(extra or {}), "history": self.history}, indent=2, default=str))
        return d / f"{name}.npz"

    @classmethod
    def load(cls, name="era5_pinn"):
        d = output_dir() / "era5_pinn"
        meta = json.loads((d / f"{name}.json").read_text())
        z = np.load(d / f"{name}.npz")
        obj = cls(Config(**meta["config"]), n_features=len(meta["feature_names"]))
        obj.mu, obj.sd = z["mu"], z["sd"]
        obj.net.p = {k: z[k] for k in ("W1", "b1", "W2", "b2", "W3", "b3")}
        obj.meta, obj.history = meta, meta.get("history", [])
        return obj


# -------------------------------------------------------------------- evaluation and baselines
def evaluate_rows(S, prof_mask, predict_fn, hband=(150, 500), subset=None):
    rows = np.where(prof_mask[S["row_prof"]] & (S["row_h"] >= hband[0]) & (S["row_h"] <= hband[1]))[0]
    if subset is not None:
        rows = rows[subset(S, rows)]
    if len(rows) == 0:
        return {"n": 0, "rmse_ms": np.nan, "bias_ms": np.nan, "veer_mae_deg": np.nan}
    P = S["row_prof"][rows]
    rp, rq = predict_fn(S["F"][P], S["row_h"][rows])
    s100 = S["s100"][P]
    sp_pred, sp_true = np.hypot(rp, rq) * s100, np.hypot(S["row_rpar"][rows], S["row_rperp"][rows]) * s100
    e = sp_pred - sp_true
    ang = np.degrees(np.arctan2(rq, rp) - np.arctan2(S["row_rperp"][rows], S["row_rpar"][rows]))
    ang = (ang + 180) % 360 - 180
    return {"n": int(len(rows)), "rmse_ms": float(np.sqrt(np.mean(e ** 2))), "bias_ms": float(np.mean(e)),
            "veer_mae_deg": float(np.mean(np.abs(ang)))}


def power_law(alpha):
    return lambda F, z: ((np.asarray(z) / 100.0) ** alpha, np.zeros(len(z)))


def fit_stability_power_law(S, train_mask):
    """Classical baseline: one exponent per stability class (dtheta/dz K/km: <-2 unstable, >2 stable, else neutral)."""
    rows = np.where(train_mask[S["row_prof"]] & (S["row_h"] > 20) & (S["row_h"] <= 1000))[0]
    P = S["row_prof"][rows]
    cls = np.digitize(S["dthdz"][P], [-2.0, 2.0])
    x = np.log(S["row_h"][rows] / 100.0)
    y = np.log(np.maximum(np.hypot(S["row_rpar"][rows], S["row_rperp"][rows]), 1e-3))
    alphas = {}
    for k in (0, 1, 2):
        m = cls == k
        alphas[k] = float(np.sum(x[m] * y[m]) / np.sum(x[m] ** 2)) if m.sum() > 10 else 1 / 7
    idx_dth = S["feature_names"].index("dthdz_Kkm")

    def fn(F, z):
        a = np.vectorize(alphas.get)(np.digitize(F[:, idx_dth], [-2.0, 2.0]))
        return (np.asarray(z) / 100.0) ** a, np.zeros(len(z))
    return fn, {"unstable": alphas[0], "neutral": alphas[1], "stable": alphas[2]}


def negative_shear_rows(S, rows):
    return np.hypot(S["row_rpar"][rows], S["row_rperp"][rows]) < 1.0
