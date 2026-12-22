# export13.py   python export13.py --root data/biovid   -> eda13_pipeline.onnx
import argparse, numpy as np, torch, torch.nn as nn
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from biovid_io import load_cached, feat13, znorm_per_subject
p = argparse.ArgumentParser(); p.add_argument("--root", default="data/biovid"); a = p.parse_args()
X, y, s = load_cached(a.root); X16 = resample_poly(X, 1, 32, axis=1)[:, :88].astype(np.float32)
F = np.array([feat13(x, 16) for x in X16]); clf = LogisticRegression(max_iter=2000).fit(znorm_per_subject(F, s), y)
mu, sd = F.mean(0), F.std(0) + 1e-8          # placeholder calibration stats (replaced per wearer on device)

class Pipe(nn.Module):
    def __init__(m):
        super().__init__(); fs, n = 16.0, 88
        t = torch.arange(n, dtype=torch.float32) / fs
        m.register_buffer("t", t); m.register_buffer("tc", t - t.mean())
        m.register_buffer("mu", torch.tensor(mu, dtype=torch.float32)); m.register_buffer("sd", torch.tensor(sd, dtype=torch.float32))
        m.register_buffer("w", torch.tensor(clf.coef_[0], dtype=torch.float32)); m.register_buffer("b", torch.tensor(clf.intercept_, dtype=torch.float32))
        m.fs, m.n = fs, n
    def forward(m, x):                                   # x: [1, 88]
        x0 = x - x[:, :16].mean(1, keepdim=True)
        mean = x0.mean(1, keepdim=True); sdv = ((x0 - mean) ** 2).mean(1, keepdim=True).sqrt()
        mx = x0.max(1, keepdim=True)[0]; mn = x0.min(1, keepdim=True)[0]
        d = torch.cat([x0[:, 1:2] - x0[:, 0:1], (x0[:, 2:] - x0[:, :-2]) / 2, x0[:, -1:] - x0[:, -2:-1]], 1) * m.fs
        dm = d.mean(1, keepdim=True); dsd = ((d - dm) ** 2).mean(1, keepdim=True).sqrt()
        slope = ((m.tc * (x0 - mean)).sum(1, keepdim=True)) / (m.tc ** 2).sum()
        le = x0[:, 44:].mean(1, keepdim=True) - x0[:, :44].mean(1, keepdim=True)
        eq = (x0 == mx).float(); tmax = (eq * m.t).sum(1, keepdim=True) / eq.sum(1, keepdim=True)
        r = torch.relu(x0); area = ((r[:, 1:] + r[:, :-1]) * 0.5 / m.fs).sum(1, keepdim=True)
        f = torch.cat([mean, sdv, mx, mn, mx - mn, x0[:, -1:], slope, dm, d.max(1, keepdim=True)[0], dsd, le, tmax, area], 1)
        z = ((f - m.mu) / m.sd * m.w).sum(1, keepdim=True) + m.b
        return torch.sigmoid(z)

net = Pipe().eval(); xt = torch.tensor(X16[:1])
ref = clf.predict_proba(((feat13(X16[0], 16) - mu) / sd)[None])[0, 1]
print("ONNX-graph vs sklearn prob:", float(net(xt)), float(ref))
torch.onnx.export(net, xt, "eda13_pipeline.onnx", opset_version=13, input_names=["x"], output_names=["p"])
print("saved eda13_pipeline.onnx")
