"""Physics-informed neural network (PINN) for the vertical wind-profile ratio r(z) = U(z) / U(150 m).

Why: NIWE (main dataset) gives the wind climate at 150 m only; AWE systems fly higher. The PINN learns
how wind changes with height across India from IGRA radiosondes (secondary dataset), constrained by
boundary-layer physics, and is then applied to every NIWE grid point.

Pure NumPy implementation (no PyTorch needed): MLP, analytic back-propagation, Adam.

Model
  inputs  x = [ (lat-22)/8, (lon-80)/10, elev_km, s ],  s = ln(z / 150 m)
  network o = MLP(x) (tanh, 2 hidden layers)
  exponent alpha(x) = softplus(o) >= 0
  ratio   r = exp(s * alpha) = (z/150)^alpha
Hard constraints (by construction): r(150 m) = 1 exactly (anchor to NIWE); r > 0; r -> 0 as z -> 0.
Soft physics losses (collocation points over India's lat/lon/elevation range):
  L_sl   : neutral surface-layer similarity — U linear in ln z for 20 <= z <= 100 m,
           residual d^2 r / d(ln z)^2 = 0 (central finite differences, step 0.1 in ln z)
  L_real : realisability — alpha <= 0.6 (stronger shear is not supported as a climatological mean)
Data loss: weighted MSE of r against IGRA station ratios (weights ~ sqrt(sample count)).
Total: L = L_data + lambda_phys * L_sl + lambda_real * L_real + weight_decay * ||W||^2.

Evaluation: leave-stations-out cross-validation (GroupKFold by station), compared with the 1/7 power
law, a fitted global power law, and the same network with lambda_phys = 0 (ablation).
Limitations: neutral-similarity prior ignores stability; IGRA samples ~05:30 and ~17:30 IST only;
~tens of stations limit spatial generalisation; climatological ratios, not hourly profiles.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from awe_atlas.utils.configuration import output_dir
from awe_atlas.utils.provenance import code_version, utcnow_iso

LN150 = np.log(150.0)


@dataclass
class PINNConfig:
    hidden: int = 24
    epochs: int = 3000
    lr: float = 3e-3
    lambda_phys: float = 0.05
    lambda_real: float = 1.0
    weight_decay: float = 1e-5
    n_colloc: int = 1500
    seed: int = 0


def features(lat, lon, elev_m, z):
    lat, lon, elev_m, z = (np.asarray(a, float) for a in (lat, lon, elev_m, z))
    return np.column_stack([(lat - 22.0) / 8.0, (lon - 80.0) / 10.0, np.nan_to_num(elev_m) / 1000.0, np.log(z) - LN150])


def _softplus(o):
    return np.logaddexp(0.0, o)


def _sigmoid(o):
    return 0.5 * (1.0 + np.tanh(0.5 * o))


class MLP:
    def __init__(self, n_in: int, hidden: int, seed: int):
        rng = np.random.default_rng(seed)
        def glorot(a, b):
            return rng.normal(0, np.sqrt(2.0 / (a + b)), (a, b))
        self.p = {"W1": glorot(n_in, hidden), "b1": np.zeros(hidden), "W2": glorot(hidden, hidden), "b2": np.zeros(hidden),
                  "W3": glorot(hidden, 1) * 0.1, "b3": np.array([-1.5])}  # softplus(-1.5) ~ 0.2 initial exponent

    def forward(self, X):
        p = self.p
        a1 = np.tanh(X @ p["W1"] + p["b1"])
        a2 = np.tanh(a1 @ p["W2"] + p["b2"])
        o = (a2 @ p["W3"] + p["b3"]).ravel()
        return o, (X, a1, a2)

    def backward(self, cache, g_o):
        X, a1, a2 = cache
        p = self.p
        g = {}
        go = g_o[:, None]
        g["W3"] = a2.T @ go
        g["b3"] = go.sum(0)
        d2 = (go @ p["W3"].T) * (1 - a2 ** 2)
        g["W2"] = a1.T @ d2
        g["b2"] = d2.sum(0)
        d1 = (d2 @ p["W2"].T) * (1 - a1 ** 2)
        g["W1"] = X.T @ d1
        g["b1"] = d1.sum(0)
        return g


class PINNProfile:
    """Trained profile model with .ratio(lat, lon, elev_m, z)."""

    def __init__(self, cfg: PINNConfig | None = None):
        self.cfg = cfg or PINNConfig()
        self.net = MLP(4, self.cfg.hidden, self.cfg.seed)
        self.history: list[dict] = []
        self.meta: dict = {}
        self.name = f"PINN (lambda_phys={self.cfg.lambda_phys})"

    # ----------------------------------------------------------- prediction
    def _r_alpha(self, X):
        o, cache = self.net.forward(X)
        a = _softplus(o)
        r = np.exp(X[:, 3] * a)
        return r, a, o, cache

    def ratio(self, lat, lon, elev_m, z):
        n = np.broadcast(np.asarray(lat), np.asarray(z)).shape
        X = features(np.broadcast_to(lat, n).ravel(), np.broadcast_to(lon, n).ravel(),
                     np.broadcast_to(elev_m, n).ravel(), np.broadcast_to(z, n).ravel())
        return self._r_alpha(X)[0].reshape(n)

    # ----------------------------------------------------------- training
    def _colloc(self, rng, n, zlo, zhi):
        lat = rng.uniform(7, 36, n)
        lon = rng.uniform(68, 97, n)
        elev = rng.uniform(0, 2500, n)
        z = np.exp(rng.uniform(np.log(zlo), np.log(zhi), n))
        return features(lat, lon, elev, z)

    def fit(self, table: pd.DataFrame, verbose_every: int = 0):
        c = self.cfg
        rng = np.random.default_rng(c.seed)
        d = table[(table["height_m"] != 150) & table["ratio"].notna()]
        X = features(d["lat"], d["lon"], d["elev_m"], d["height_m"])
        y = d["ratio"].to_numpy(float)
        w = np.sqrt(d["n"].to_numpy(float))
        w = w / w.mean()
        Xs = self._colloc(rng, c.n_colloc, 20, 100)        # surface-layer collocation
        Xr = self._colloc(rng, c.n_colloc, 20, 1500)       # realisability collocation
        dt = 0.1
        Xm, Xp = Xs.copy(), Xs.copy()
        Xm[:, 3] -= dt
        Xp[:, 3] += dt
        m = {k: np.zeros_like(v) for k, v in self.net.p.items()}
        v2 = {k: np.zeros_like(v) for k, v in self.net.p.items()}
        b1, b2, eps = 0.9, 0.999, 1e-8
        for ep in range(1, c.epochs + 1):
            grads = {k: np.zeros_like(v) for k, v in self.net.p.items()}

            def acc(g):
                for k in grads:
                    grads[k] += g[k]
            # data loss
            r, a, o, cache = self._r_alpha(X)
            res = r - y
            L_data = float(np.sum(w * res ** 2) / len(y))
            g_r = 2 * w * res / len(y)
            acc(self.net.backward(cache, g_r * r * X[:, 3] * _sigmoid(o)))
            # physics: surface-layer similarity d2r/dt2 = 0
            L_sl = 0.0
            if c.lambda_phys > 0:
                outs = [self._r_alpha(Z) for Z in (Xm, Xs, Xp)]
                R = (outs[2][0] - 2 * outs[1][0] + outs[0][0]) / dt ** 2
                L_sl = float(np.mean(R ** 2))
                gR = c.lambda_phys * 2 * R / len(R) / dt ** 2
                for coef, (rr, aa, oo, cc), Z in zip((1.0, -2.0, 1.0), outs, (Xm, Xs, Xp)):
                    acc(self.net.backward(cc, coef * gR * rr * Z[:, 3] * _sigmoid(oo)))
            # realisability: alpha <= 0.6
            rr, aa, oo, cc = self._r_alpha(Xr)
            ex = np.maximum(aa - 0.6, 0.0)
            L_real = float(np.mean(ex ** 2))
            acc(self.net.backward(cc, c.lambda_real * 2 * ex / len(ex) * _sigmoid(oo)))
            # weight decay
            for k in ("W1", "W2", "W3"):
                grads[k] += 2 * c.weight_decay * self.net.p[k]
            # Adam
            for k in self.net.p:
                m[k] = b1 * m[k] + (1 - b1) * grads[k]
                v2[k] = b2 * v2[k] + (1 - b2) * grads[k] ** 2
                self.net.p[k] -= c.lr * (m[k] / (1 - b1 ** ep)) / (np.sqrt(v2[k] / (1 - b2 ** ep)) + eps)
            if ep % 100 == 0 or ep == 1:
                self.history.append({"epoch": ep, "L_data": L_data, "L_surface_layer": L_sl, "L_realisability": L_real})
                if verbose_every and ep % verbose_every == 0:
                    print(self.history[-1])
        self.meta.update(trained_utc=utcnow_iso(), n_rows=int(len(y)), stations=sorted(d["station_id"].unique().tolist()),
                         config=asdict(c), code_version=code_version())
        return self

    # ----------------------------------------------------------- persistence
    def save(self, path=None, extra: dict | None = None):
        d = output_dir() / "pinn"
        d.mkdir(parents=True, exist_ok=True)
        path = path or d / "pinn_profile_model.npz"
        np.savez(path, **self.net.p)
        meta = {**self.meta, **(extra or {}), "history": self.history}
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str))
        return path

    @classmethod
    def load(cls, path=None):
        path = path or output_dir() / "pinn" / "pinn_profile_model.npz"
        meta = json.loads(path.with_suffix(".json").read_text())
        obj = cls(PINNConfig(**meta["config"]))
        z = np.load(path)
        obj.net.p = {k: z[k] for k in z.files}
        obj.meta, obj.history = meta, meta.get("history", [])
        return obj


# ---------------------------------------------------------------- baselines and evaluation
def fit_global_alpha(table: pd.DataFrame) -> float:
    d = table[(table["height_m"] != 150) & (table["ratio"] > 0)]
    x = np.log(d["height_m"] / 150.0)
    w = np.sqrt(d["n"])
    return float(np.sum(w * x * np.log(d["ratio"])) / np.sum(w * x * x))


def _metrics(pred, d):
    e = pred - d["ratio"].to_numpy()
    e_ms = e * d["U150_mean"].to_numpy()
    return {"rmse_ratio": float(np.sqrt(np.mean(e ** 2))), "bias_ratio": float(np.mean(e)),
            "rmse_ms": float(np.sqrt(np.mean(e_ms ** 2))), "n": int(len(e))}


def cross_validate(table: pd.DataFrame, cfg: PINNConfig | None = None, n_folds: int = 5, seed: int = 0) -> pd.DataFrame:
    """Leave-stations-out CV. Returns per-fold metrics for every model."""
    cfg = cfg or PINNConfig()
    t = table[table["ratio"].notna()]
    stations = np.array(sorted(t["station_id"].unique()))
    if len(stations) < 3:
        raise ValueError(f"need >= 3 stations for leave-stations-out CV, have {len(stations)}")
    n_folds = min(n_folds, len(stations))
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(stations), n_folds)
    rows = []
    for k, test_st in enumerate(folds):
        tr = t[~t["station_id"].isin(test_st)]
        te = t[t["station_id"].isin(test_st) & (t["height_m"] != 150)]
        if te.empty:
            continue
        z = te["height_m"].to_numpy()
        alpha = fit_global_alpha(tr)
        models = {"power law 1/7": (z / 150) ** (1 / 7), f"fitted power law": (z / 150) ** alpha}
        for lam, name in ((0.0, "NN without physics (ablation)"), (cfg.lambda_phys, "PINN")):
            c = PINNConfig(**{**asdict(cfg), "lambda_phys": lam})
            mdl = PINNProfile(c).fit(tr)
            models[name] = mdl.ratio(te["lat"].to_numpy(), te["lon"].to_numpy(), te["elev_m"].to_numpy(), z)
        for name, pred in models.items():
            rows.append({"fold": k, "model": name, "test_stations": ",".join(test_st), **_metrics(pred, te)})
    return pd.DataFrame(rows)


def summarise_cv(cv: pd.DataFrame) -> pd.DataFrame:
    s = cv.groupby("model").agg(rmse_ratio=("rmse_ratio", "mean"), rmse_ratio_sd=("rmse_ratio", "std"),
                                rmse_ms=("rmse_ms", "mean"), bias_ratio=("bias_ratio", "mean"), folds=("fold", "nunique"))
    best = s["rmse_ratio"].idxmin()
    s["best"] = s.index == best
    pinn = cv[cv.model == "PINN"].set_index("fold")["rmse_ratio"]
    abl = cv[cv.model == "NN without physics (ablation)"].set_index("fold")["rmse_ratio"]
    folds_improved = int((pinn < abl).sum())
    s.attrs["physics_helps_in_folds"] = f"{folds_improved}/{len(pinn)}"
    return s.sort_values("rmse_ratio")


def train_and_save(table: pd.DataFrame, cfg: PINNConfig | None = None, n_folds: int = 5) -> dict:
    cfg = cfg or PINNConfig()
    cv = cross_validate(table, cfg, n_folds)
    summ = summarise_cv(cv)
    model = PINNProfile(cfg).fit(table)
    pinn_rmse = float(summ.loc["PINN", "rmse_ratio"])
    path = model.save(extra={"cv_summary": summ.reset_index().to_dict(orient="records"),
                             "physics_helps_in_folds": summ.attrs["physics_helps_in_folds"],
                             "cv_rmse_ratio": pinn_rmse, "fitted_global_alpha": fit_global_alpha(table)})
    d = output_dir() / "pinn"
    cv.to_csv(d / "cv_folds.csv", index=False)
    summ.to_csv(d / "cv_summary.csv")
    return {"model": model, "path": path, "cv": cv, "summary": summ}
