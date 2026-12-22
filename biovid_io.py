# biovid_io.py — shared BioVid Part A loader + 13 features (same definitions as the paper)
import os, glob, re, numpy as np, pandas as pd
FS = 512
_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

def load_cached(root, cache="data/biovid_gsr.npz"):
    if os.path.exists(cache):
        d = np.load(cache); print(f"BioVid (cache): {len(d['y'])} trials, {len(set(d['s']))} participants"); return d["X"], d["y"], d["s"]
    files = sorted(glob.glob(os.path.join(root, "**", "*_bio.csv"), recursive=True))
    if not files: raise SystemExit(f"No *_bio.csv under {root}")
    X, y, s = [], [], []
    for f in files:
        m = re.search(r"-(BL1|PA1|PA2|PA3|PA4)-", os.path.basename(f))
        if not m or m.group(1) not in ("BL1", "PA4"): continue
        d = pd.read_csv(f, sep=None, engine="python"); d.columns = [c.strip().lower() for c in d.columns]
        X.append(d["gsr"].to_numpy(float)); y.append(int(m.group(1) == "PA4")); s.append(os.path.basename(f).split("-")[0])
    L = min(map(len, X)); X = np.stack([x[:L] for x in X]); y = np.array(y); s = np.array(s)
    np.savez_compressed(cache, X=X, y=y, s=s)
    print(f"BioVid: {len(y)} trials, {len(set(s))} participants, {L} samples/trial"); return X, y, s

def feat13(x, fs=FS):
    """mean, sd, max, min, range, final, slope, d-mean, d-max, d-sd, late-early, t(max), positive area; rel. to first second"""
    x = np.asarray(x, float); nb = max(1, int(fs)); x0 = x - x[:nb].mean()
    t = np.arange(len(x0)) / fs; dx = np.gradient(x0, 1 / fs); h = len(x0) // 2
    return np.array([x0.mean(), x0.std(), x0.max(), x0.min(), np.ptp(x0), x0[-1], np.polyfit(t, x0, 1)[0],
                     dx.mean(), dx.max(), dx.std(), x0[h:].mean() - x0[:h].mean(), np.argmax(x0) / fs,
                     _trapz(np.clip(x0, 0, None), dx=1 / fs)])

def znorm_per_subject(F, s):
    F = F.copy()
    for u in np.unique(s): k = s == u; F[k] = (F[k] - F[k].mean(0)) / (F[k].std(0) + 1e-8)
    return F
