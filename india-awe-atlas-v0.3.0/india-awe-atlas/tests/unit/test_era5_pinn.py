import numpy as np

from awe_atlas.era5pinn import dataset as ds
from awe_atlas.era5pinn import train
from awe_atlas.era5pinn.model import Config, ERA5ProfilePINN
from tests.synthetic_era5 import synth


def test_samples_and_split():
    S = ds.build_samples(synth(nt=24, ny=12, nx=12), n_profiles=3000)
    assert S["F"].shape[1] == len(ds.FEATURES) and len(S["row_h"]) > 3000
    assert np.all(S["row_h"] > 0)
    sp = ds.split(S)
    assert not (sp["train"] & sp["test"]).any()
    # no tile and no day shared between train and test
    assert not set(S["tile"][sp["train"]]) & set(S["tile"][sp["test"]])
    assert not set(S["day"][sp["train"]]) & set(S["day"][sp["test"]])


def test_anchor_exact_and_training_runs():
    A = synth(nt=40, ny=16, nx=16)
    r = train.run(("SYN",), n_profiles=6000, cfg=Config(epochs=3, hidden=32), arrays=[A], verbose=False)
    m = ERA5ProfilePINN.load()
    F = np.tile(np.nanmean(ds.build_samples(A, 200)["F"], 0), (3, 1))
    rp, rq = m.predict(F, np.array([100.0, 100.0, 100.0]))
    assert np.allclose(rp, 1.0) and np.allclose(rq, 0.0)          # hard 100 m anchor
    assert set(r["results"]["model"]) >= {"ERA5 PINN", "NN without physics (ablation)", "stability-class power law"}
