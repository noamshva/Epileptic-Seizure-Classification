"""The SCTN classifier (three layers of SCTN neurons), its training and the detection rule."""
import numpy as np
import torch
import torch.nn as nn

from . import config as C

V_TH = 1.0                       # firing threshold
LF = 3                           # leakage factor: the membrane loses 1/8 of its value every step
SLOPE = 10.0                     # steepness of the surrogate gradient
BATCH = 128


class _Spike(torch.autograd.Function):
    """Step function in the forward pass, smooth surrogate gradient in the backward pass."""

    @staticmethod
    def forward(ctx, v):
        ctx.save_for_backward(v)
        return (v > 0).float()

    @staticmethod
    def backward(ctx, grad):
        (v,) = ctx.saved_tensors
        return grad / (SLOPE * v.abs() + 1.0) ** 2


def sctn_step(mem, cur):
    """SCTN neuron with binary activation: integrate, fire, leak, reset."""
    mem = mem + cur
    spk = _Spike.apply(mem - V_TH)
    mem = mem - mem * 2.0 ** -LF
    return mem * (1.0 - spk.detach()), spk


def sctn_integrate(mem, cur):
    """Output neuron: integrate and leak, without firing."""
    mem = mem + cur
    return mem - mem * 2.0 ** -LF


class SCTNClassifier(nn.Module):
    """280 input neurons -> 64 hidden neurons -> 2 output neurons.

    x [windows, 200 time steps, 280 resonators]: standardized spike counts.
    Returns the class scores (mean membrane potential of the output neurons).
    """

    def __init__(self, n_in=len(C.CHANNELS) * len(C.RESONATORS), n_hidden=64, n_out=2):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(n_in))
        self.bias = nn.Parameter(torch.full((n_in,), 0.5))
        self.fc1 = nn.Linear(n_in, n_hidden)
        self.fc2 = nn.Linear(n_hidden, n_out)

    def forward(self, x, record=False):
        steps = x.shape[1]
        m0 = x.new_zeros(x.shape[0], self.gain.numel())
        m1 = x.new_zeros(x.shape[0], self.fc1.out_features)
        m2 = x.new_zeros(x.shape[0], self.fc2.out_features)
        total = torch.zeros_like(m2)
        rec = {"input": [], "hidden": [], "output": []}
        for t in range(steps):
            m0, s0 = sctn_step(m0, x[:, t] * self.gain + self.bias)
            m1, s1 = sctn_step(m1, self.fc1(s0))
            m2 = sctn_integrate(m2, self.fc2(s1))
            total = total + m2
            if record:
                rec["input"].append(s0); rec["hidden"].append(s1); rec["output"].append(m2)
        scores = total / steps
        if record:
            return scores, {k: torch.stack(v, dim=1).detach().numpy() for k, v in rec.items()}
        return scores


def _stats(X, idx, chunk=256):
    """Mean and standard deviation of the spike counts of each resonator, over the training windows."""
    n = 0; s = np.zeros(X.shape[2]); ss = np.zeros(X.shape[2])
    for i in range(0, len(idx), chunk):
        a = X[idx[i:i + chunk]].astype(np.float64)
        n += a.shape[0] * a.shape[1]; s += a.sum(axis=(0, 1)); ss += (a ** 2).sum(axis=(0, 1))
    mu = s / n
    sd = np.sqrt(np.maximum(ss / n - mu ** 2, 0.0))
    sd[sd == 0] = 1.0
    return torch.tensor(mu, dtype=torch.float32), torch.tensor(sd, dtype=torch.float32)


def train(X, y, train_idx, seed=0, epochs=60, lr=0.002, clip=1.0, verbose=True):
    """Train the classifier on the windows train_idx. Returns (model, loss of every epoch).

    X [n, 200, 280] int16 spike counts, y [n] labels (1 = seizure).
    """
    torch.set_num_threads(1)                                 # faster for this small network
    torch.manual_seed(seed)
    mu, sd = _stats(X, train_idx)
    Xt = torch.from_numpy(X); yt = torch.tensor(y, dtype=torch.long)
    tr = torch.as_tensor(train_idx)
    n_pos = int(y[train_idx].sum()); n_neg = len(train_idx) - n_pos
    w = torch.tensor([len(train_idx) / (2 * n_neg), len(train_idx) / (2 * n_pos)], dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=w)                  # balances the two classes

    net = SCTNClassifier(X.shape[-1])
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    history = []
    for ep in range(epochs):
        perm = torch.randperm(len(tr), generator=g)
        losses = []
        for i in range(0, len(perm), BATCH):
            idx = tr[perm[i:i + BATCH]]
            loss = loss_fn(net((Xt[idx].float() - mu) / sd), yt[idx])
            losses.append(float(loss))
            opt.zero_grad(); loss.backward()
            if clip:
                nn.utils.clip_grad_norm_(net.parameters(), clip)
            opt.step()
        history.append(float(np.mean(losses)))
        if verbose and (ep + 1) % 10 == 0:
            print(f"  epoch {ep + 1:3d}/{epochs}   loss {history[-1]:.4f}")
    net.mu, net.sd = mu, sd
    return net.eval(), history


def predict(net, X, idx, record=False):
    """(P(seizure), decision) for the windows idx. record=True also returns the spikes of the layers."""
    idx = torch.as_tensor(idx); Xt = torch.from_numpy(X)
    scores, recs = [], []
    with torch.no_grad():
        for i in range(0, len(idx), 512):
            out = net((Xt[idx[i:i + 512]].float() - net.mu) / net.sd, record=record)
            if record:
                recs.append(out[1]); out = out[0]
            scores.append(out)
    scores = torch.cat(scores)
    prob = torch.softmax(scores, dim=1)[:, 1].numpy()
    pred = scores.argmax(dim=1).numpy()
    if record:
        return prob, pred, {k: np.concatenate([r[k] for r in recs]) for k in recs[0]}
    return prob, pred


def quantize(net, bits):
    """Copy of the classifier with every weight tensor rounded to `bits` bits."""
    import copy
    q = copy.deepcopy(net)
    with torch.no_grad():
        for p in q.parameters():
            step = p.abs().max() / (2 ** (bits - 1) - 1)
            if step > 0:
                p.copy_(torch.round(p / step) * step)
    return q


def find_detections(start_s, flagged, k=C.DETECTION_RUN):
    """Detection times for a recording: a detection is declared when k windows in a row are flagged.

    start_s: start time of every window (s), flagged: window decisions (0 or 1).
    Returns the time at which each detection is declared (end of the k-th window).
    A break of more than 2.5 s between windows starts a new segment.
    """
    order = np.argsort(start_s)
    t = np.asarray(start_s, float)[order]; f = np.asarray(flagged)[order]
    out, run = [], 0
    for i in range(len(t)):
        if i and t[i] - t[i - 1] > 2.5:
            run = 0
        run = run + 1 if f[i] else 0
        if run == k:
            out.append(t[i] + C.WINDOW_S)
    return out
