"""Check the PyTorch SCTN layers against the sctn library's SCTNeuron.

Trains one leave-one-recording-out fold with NEURON=sctn, rebuilds the trained
network from SCTNeuron objects (BINARY activation, leakage_period 0) and compares
every spike and the output on held-out windows. With INPUT=bins the input
normalisation is folded into the first layer, so the SCTNeurons receive the raw
spike counts of the resonators.

Usage: NEURON=sctn [INPUT=bins READOUT=membrane ...] python archive/verify_sctn_classifier.py chb22 [n_windows]
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sctn.spiking_neuron import BINARY, SCTNeuron

_SRC = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("snn3c", _SRC / "3c.run_classify_snn_chbmit.py")
snn = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(snn)
F = snn.F
NO_FIRE = 5e5            # above the membrane clip, so the neuron only integrates


def _layer(W, theta, thresh=snn.THRESH):
    return [SCTNeuron(np.atleast_1d(w).astype(np.float64), leakage_factor=snn.LF, leakage_period=0,
                      theta=float(t), activation_function=BINARY, threshold_pulse=thresh)
            for w, t in zip(W, theta)]


def _cycle(layer, pre):
    return np.array([n.ctn_cycle(pre[[i]] if len(n.synapses_weights) == 1 else pre, True)
                     for i, n in enumerate(layer)], dtype=np.float64)


def library_forward(net, x, w_in, th_in):
    """x [steps, D] raw input. Returns encoder spikes, hidden spikes, output per class."""
    p = {k: v.detach().double().numpy() for k, v in net.state_dict().items()}
    mem_out = snn.READOUT == "membrane"
    enc = _layer(w_in, th_in)
    hid = _layer(p["fc1.weight"], p["fc1.bias"])
    out = _layer(p["fc2.weight"], p["fc2.bias"], NO_FIRE if mem_out else snn.THRESH)
    S0, S1, acc = [], [], np.zeros(len(out))
    for t in range(len(x)):
        s0 = _cycle(enc, x[t]); s1 = _cycle(hid, s0); s2 = _cycle(out, s1)
        acc += np.array([n.membrane_potential for n in out]) if mem_out else s2
        S0.append(s0); S1.append(s1)
    return np.array(S0), np.array(S1), acc / len(x)


def torch_forward(net, xn):
    """xn [steps, D] normalised input, float64. Same outputs as library_forward."""
    net = net.double()
    m0 = torch.zeros(1, xn.shape[1], dtype=torch.float64)
    m1 = torch.zeros(1, net.fc1.out_features, dtype=torch.float64)
    m2 = torch.zeros(1, net.fc2.out_features, dtype=torch.float64)
    S0, S1, acc = [], [], torch.zeros_like(m2)
    with torch.no_grad():
        for t in range(len(xn)):
            m0, s0 = snn._sctn(m0, xn[t:t + 1] * net.gain + net.bias); s0 = s0.double()
            m1, s1 = snn._sctn(m1, net.fc1(s0)); s1 = s1.double()
            if snn.READOUT == "membrane":
                m2 = snn._sctn_integrate(m2, net.fc2(s1)); acc += m2
            else:
                m2, s2 = snn._sctn(m2, net.fc2(s1)); acc += s2
            S0.append(s0[0].numpy()); S1.append(s1[0].numpy())
    return np.array(S0), np.array(S1), acc[0].numpy() / len(xn)


def main():
    assert snn.NEURON == "sctn", "run with NEURON=sctn"
    subj = sys.argv[1] if len(sys.argv) > 1 else "chb22"
    n_win = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    bins = snn.INPUT == "bins"
    X, y, g = F.load_bins(subj) if bins else F.load_cached(subj, snn.FEATURE_LEVEL)
    tr, te = next(LeaveOneGroupOut().split(X, y, groups=g))
    net, mu, sd = snn.fit_predict(X, y, tr, te, keep_net=True)[-1]
    gain = net.gain.detach().double().numpy(); bias = net.bias.detach().double().numpy()
    if bins:
        mu, sd = mu.double().numpy(), sd.double().numpy()
        w_in, th_in = gain / sd, bias - gain * mu / sd
    else:
        sc = StandardScaler().fit(X[tr])
        w_in, th_in = gain, bias
    pick = np.random.default_rng(0).choice(te, min(n_win, len(te)), replace=False)
    tot = np.zeros(2); bad = np.zeros(2); fired = np.zeros(2); dmax = 0.0; agree = 0
    for i in pick:
        if bins:
            raw = X[i].astype(np.float64); xn = torch.from_numpy((raw - mu) / sd)
        else:
            raw = np.tile(sc.transform(X[i:i + 1]).astype(np.float32).astype(np.float64), (snn.T, 1))
            xn = torch.from_numpy(raw)
        a0, a1, ao = library_forward(net, raw, w_in, th_in)
        b0, b1, bo = torch_forward(net, xn)
        fired += [a0.sum(), a1.sum()]; tot += [a0.size, a1.size]; bad += [(a0 != b0).sum(), (a1 != b1).sum()]
        dmax = max(dmax, float(np.abs(ao - bo).max())); agree += int(ao.argmax() == bo.argmax())
    print(f"{subj} input={snn.INPUT} readout={snn.READOUT} LF={snn.LF}: {len(pick)} windows")
    print(f"  encoder spikes: {int(bad[0])} of {int(tot[0])} differ (firing rate {fired[0] / tot[0]:.3f})")
    print(f"  hidden spikes:  {int(bad[1])} of {int(tot[1])} differ (firing rate {fired[1] / tot[1]:.3f})")
    print(f"  output: max abs difference {dmax:.3g}, same decision in {agree} of {len(pick)} windows")


if __name__ == "__main__":
    main()
