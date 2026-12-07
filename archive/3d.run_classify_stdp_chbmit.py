"""Seizure vs non-seizure classifier from SCTN neurons trained with supervised STDP.

No gradients. The 40 burstiness features are rate-coded into spike trains
(accumulate-and-overflow, as the SCTN IDENTITY activation does), plus one
always-on bias input. Two output SCTN neurons (BINARY activation, leak 2^-LF
every step, reset to zero) are trained with the rule of
sctn.learning_rules.supervised_stdp: each synapse keeps a trace P of its input
spikes (P = min(decay * P + A * pre, 1), with A = LR and decay = 1 - 2^-LF), a
missing wanted spike adds P to the weight and an unwanted spike subtracts it. The neuron of the true class should fire, the other should not.

With INPUT=bins no feature is computed outside the network. The 10-ms spike
counts of each resonator drive one fixed, untrained SCTN neuron (single synapse
1/sd, theta = -mean/sd + BURST_THETA, from the training windows), which fires when
the resonator output swings above its usual level. The STDP layer reads these
280 spike trains.

Same leave-one-recording-out protocol as the SVM and the SNN.

Usage: python -u archive/3d.run_classify_stdp_chbmit.py [chb01 ...]
Env: T=100 EPOCHS=20 LR=0.002 LF=3 WMAX=1 SEED=0 WORKERS=4 TAG=
     FEATURE_LEVEL = band (default) | resonator
     INPUT = features (default) | bins      BURST_THETA=0
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))
import features as F                                                    # noqa: E402

FEATURE_LEVEL = os.environ.get("FEATURE_LEVEL", "band")
T = int(os.environ.get("T", 100))
EPOCHS = int(os.environ.get("EPOCHS", 20))
LR = float(os.environ.get("LR", 0.002))
LF = int(os.environ.get("LF", 3))
WMAX = float(os.environ.get("WMAX", 1.0))
SEED = int(os.environ.get("SEED", 0))
TAG = os.environ.get("TAG", "")
INPUT = os.environ.get("INPUT", "features")
BURST_THETA = float(os.environ.get("BURST_THETA", 0.0))
_LEAK = 2.0 ** -LF
_GAIN = 2.0 ** (LF - 3) if LF >= 3 else 1.0
THRESH = 1.0
OUT_DIR = Path(os.environ.get("PIPELINE_DATA_ROOT", str(_SCRIPT_DIR.parent))) / "output_data" / "results"


def encode(X, lo, hi):
    """Features -> spike trains [N, T, D+1] (last input always on). Rate = position between lo and hi."""
    r = np.clip((X - lo) / (hi - lo), 0.0, 1.0)
    acc = np.zeros_like(r); out = np.ones((len(X), T, X.shape[1] + 1), np.uint8)
    for t in range(T):
        acc += r
        s = acc >= 1.0
        acc -= s
        out[:, t, :-1] = s
    return out


def burst_layer(X, tr, chunk=256):
    """Binned counts [N, steps, D] -> spikes of one fixed SCTN neuron per resonator, plus the bias input."""
    n = 0; s = np.zeros(X.shape[2]); ss = np.zeros(X.shape[2])
    for i in range(0, len(tr), chunk):
        a = X[tr[i:i + chunk]].astype(np.float64)
        n += a.shape[0] * a.shape[1]; s += a.sum(axis=(0, 1)); ss += (a ** 2).sum(axis=(0, 1))
    mu = s / n; sd = np.sqrt(np.maximum(ss / n - mu ** 2, 0.0)); sd[sd == 0] = 1.0
    w, theta = 1.0 / sd, -mu / sd + BURST_THETA
    out = np.ones((X.shape[0], X.shape[1], X.shape[2] + 1), np.uint8)
    for i in range(0, len(X), chunk):
        a = X[i:i + chunk].astype(np.float64)
        m = np.zeros((a.shape[0], a.shape[2]))
        for t in range(a.shape[1]):
            m += _GAIN * (a[:, t] * w + theta)
            spk = m > THRESH
            m -= m * _LEAK
            m[spk] = 0.0
            out[i:i + chunk, t, :-1] = spk
    return out


@njit(cache=True)
def _run(S, y, W, order, lr, leak, gain, wmax, learn):
    """One pass over windows `order`. Returns output spike counts [len(order), 2]. Updates W in place if learn."""
    n_in = S.shape[2]
    counts = np.zeros((len(order), 2))
    P = np.zeros(n_in)
    for k in range(len(order)):
        i = order[k]
        P[:] = 0.0
        m0 = 0.0; m1 = 0.0
        for t in range(S.shape[1]):
            pre = S[i, t]
            c0 = 0.0; c1 = 0.0
            for j in range(n_in):
                if pre[j]:
                    c0 += W[0, j]; c1 += W[1, j]
                P[j] = min((1.0 - leak) * P[j] + lr * pre[j], 1.0)
            m0 += gain * c0; m1 += gain * c1
            s0 = m0 > THRESH; s1 = m1 > THRESH
            m0 -= m0 * leak; m1 -= m1 * leak
            if s0:
                m0 = 0.0
            if s1:
                m1 = 0.0
            counts[k, 0] += s0; counts[k, 1] += s1
            if learn:
                e0 = (y[i] == 0) - s0          # +1 missing wanted spike, -1 unwanted spike
                e1 = (y[i] == 1) - s1
                if e0 != 0 or e1 != 0:
                    for j in range(n_in):
                        W[0, j] = min(max(W[0, j] + e0 * P[j], -wmax), wmax)
                        W[1, j] = min(max(W[1, j] + e1 * P[j], -wmax), wmax)
    return counts


def fit_predict(X, y, tr, te, seed=SEED):
    """Train on windows tr; return (score, predicted label, mean output rate) for te."""
    if X.ndim == 3:
        S = burst_layer(X, tr)
    else:
        lo, hi = np.percentile(X[tr], 1, axis=0), np.percentile(X[tr], 99, axis=0)
        hi = np.where(hi > lo, hi, lo + 1.0)
        S = encode(X, lo, hi)
    steps = S.shape[1]
    rng = np.random.default_rng(seed)
    W = np.zeros((2, S.shape[2]))
    pos, neg = tr[y[tr] == 1], tr[y[tr] == 0]
    n = max(len(pos), len(neg))
    leak, gain = _LEAK, _GAIN
    yy = y.astype(np.int64)
    for ep in range(EPOCHS):
        # balanced epoch: the smaller class is resampled
        order = rng.permutation(np.concatenate([rng.choice(pos, n, len(pos) < n), rng.choice(neg, n, len(neg) < n)]))
        _run(S, yy, W, order, LR * (1 - ep / EPOCHS), leak, gain, WMAX, True)
    c = _run(S, yy, W, np.asarray(te), 0.0, leak, gain, WMAX, False)
    return (c[:, 1] - c[:, 0]) / steps, (c[:, 1] > c[:, 0]).astype(int), float(c.mean() / steps)


def run_patient(subj):
    try:
        X, y, g = F.load_bins(subj) if INPUT == "bins" else F.load_cached(subj, FEATURE_LEVEL)
    except FileNotFoundError as e:
        return subj, str(e)
    if len(set(g.tolist())) < 2 or y.sum() in (0, len(y)):
        return subj, "needs >=2 recordings and both classes"
    t0 = time.time()
    if X.ndim == 2:
        X = X.astype(np.float64)
    score = np.full(len(y), np.nan); pred = np.zeros(len(y), int); rates = []
    for tr, te in LeaveOneGroupOut().split(X, y, groups=g):
        if len(set(y[tr].tolist())) < 2:
            continue
        score[te], pred[te], r = fit_predict(X, y, tr, te)
        rates.append(r)
    ok = ~np.isnan(score)
    return subj, {"patient": subj, "n_rec": len(set(g.tolist())), "n_win": len(y), "seizure": int(y.sum()),
                  "loro_auc": roc_auc_score(y[ok], score[ok]), "loro_acc": float((pred[ok] == y[ok]).mean()),
                  "out_rate": float(np.mean(rates)), "seconds": time.time() - t0}


def main():
    patients = [a for a in sys.argv[1:] if not a.startswith("-")] or [p.stem for p in sorted((F.BINS_ROOT if INPUT == "bins" else F.CACHE_ROOT).glob("chb*.npz"))]
    workers = min(int(os.environ.get("WORKERS", 4)), len(patients))
    print(f"STDP {f'bins burst_theta={BURST_THETA}' if INPUT == 'bins' else FEATURE_LEVEL}: T={T} epochs={EPOCHS} lr={LR} LF={LF} wmax={WMAX} seed={SEED}"
          f" | patients: {len(patients)} | workers: {workers}", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(run_patient, s) for s in patients]):
            subj, row = fut.result()
            if isinstance(row, str):
                print(f"  {subj}: skip ({row})", flush=True); continue
            rows.append(row)
            print(f"  {subj}: AUC={row['loro_auc']:.3f} acc={row['loro_acc']:.3f} out rate={row['out_rate']:.3f}"
                  f" | {row.pop('seconds'):.0f}s", flush=True)
    if not rows:
        print("No patients classified."); return
    df = pd.DataFrame(rows).sort_values("patient")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / ("stdp_classifier_report" + (f"_{TAG}" if TAG else "") + ".csv")
    df.to_csv(out, index=False)
    print(f"\nSTDP LORO AUC: mean {df['loro_auc'].mean():.3f}  median {df['loro_auc'].median():.3f}\nSaved: {out}")


if __name__ == "__main__":
    main()
