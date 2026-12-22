"""
Shared loader for the wearable experiments (BioVid and PainMonit PMED).
Returns raw windows X (N, C, T) at a common rate, labels y, subject ids s.

BioVid : 5.5 s clips, BL1 = 0, PA4 = 1, channels from *_bio.csv (gsr, ecg, emg_trapezius)
PMED   : 5.5 s windows; pain = onset of each stimulus at the participant's highest heater level,
         no pain = 5.5 s before each stimulus with the heater at baseline (see painmonit_eda.py)
"""
import os, glob
import numpy as np, pandas as pd
from scipy.signal import resample_poly
from math import gcd

def rs(w, T):                      # anti-aliased polyphase resampling, no periodic wrap-around
    n = w.shape[-1]; g = gcd(T, n)
    out = resample_poly(w, T // g, n // g, axis=-1, padtype="line")
    return out[..., :T]

BIOVID_DIR = "/home/leibag/biovid_bio/biosignals_filtered"
PMED_DIR = "/home/leibag/painmonit/PMED/PMHDB/raw-data"

def _read_pm(f):
    for kw in ({"sep": ","}, {"sep": ";", "decimal": ","}, {"sep": ";"}, {"sep": "\t"}):
        try:
            d = pd.read_csv(f, low_memory=False, **kw)
        except Exception:
            continue
        d.columns = [c.strip() for c in d.columns]
        if "Seconds" in d.columns and pd.to_numeric(d["Seconds"], errors="coerce").notna().mean() > 0.9:
            return d.apply(pd.to_numeric, errors="coerce")
    raise SystemExit(f"Could not parse {f}")

def load(dataset, channels, rate=16, win=5.5, max_files=0):
    T = int(win * rate)
    X, y, s = [], [], []
    if dataset == "biovid":
        files = sorted(f for f in glob.glob(os.path.join(BIOVID_DIR, "**", "*_bio.csv"), recursive=True)
                       if "-BL1-" in f or "-PA4-" in f)
        if max_files: files = files[:max_files]
        for f in files:
            d = pd.read_csv(f, sep=None, engine="python"); d.columns = [c.lower() for c in d.columns]
            cols = []
            for ch in channels:
                hit = [c for c in d.columns if c.startswith(ch)]
                if not hit: raise SystemExit(f"BioVid: no column starting with '{ch}' in {list(d.columns)}")
                cols.append(hit[0])
            w = d[cols].to_numpy(float)[: int(win * 512)].T
            X.append(rs(w, T)); y.append(int("-PA4-" in f))
            s.append(os.path.basename(f).split("-")[0])
    elif dataset == "pmed_bal":          # highest vs lowest stimulus, onset windows (as pm_balanced.py --neg np)
        files = sorted(glob.glob(os.path.join(PMED_DIR, "**", "*synchronised-data.csv"), recursive=True))
        if max_files: files = files[:max_files]
        for f in files:
            d = _read_pm(f); sid = os.path.basename(f).split("-")[0]
            t = d["Seconds"].values; dt = np.nanmedian(np.diff(t))
            fs = 1 / dt if np.isfinite(dt) and dt > 0 else 250.0; n = int(round(win * fs))
            sig = np.stack([d[c].interpolate().bfill().ffill().values for c in channels])
            h = np.round(d["Heater_cleaned"].ffill().bfill().values, 1)
            lv = sorted(set(h.tolist())); base, low, top = lv[0], lv[1], lv[-1]
            on = np.where((h[1:] > base) & (h[:-1] == base))[0] + 1
            for i in on:
                if i + n > sig.shape[1]: continue
                lvl = h[min(i + n // 2, len(h) - 1)]
                if lvl in (top, low):
                    X.append(rs(sig[:, i:i + n], T)); y.append(int(lvl == top)); s.append(sid)

    else:
        files = sorted(glob.glob(os.path.join(PMED_DIR, "**", "*synchronised-data.csv"), recursive=True))
        if max_files: files = files[:max_files]
        for f in files:
            d = _read_pm(f); sid = os.path.basename(f).split("-")[0]
            t = d["Seconds"].values; dt = np.nanmedian(np.diff(t))
            fs = 1 / dt if np.isfinite(dt) and dt > 0 else 250.0; n = int(round(win * fs))
            sig = np.stack([d[c].interpolate().bfill().ffill().values for c in channels])
            h = np.round(d["Heater_cleaned"].ffill().bfill().values, 1); base, top = h.min(), h.max()
            on = np.where((h[1:] > base) & (h[:-1] == base))[0] + 1
            for i in on:
                lvl = h[min(i + n // 2, len(h) - 1)]
                if lvl == top and i + n <= sig.shape[1]:
                    X.append(resample(sig[:, i:i + n], T, axis=1)); y.append(1); s.append(sid)
                if i - n >= 0 and np.all(h[i - n:i] == base):
                    X.append(rs(sig[:, i - n:i], T)); y.append(0); s.append(sid)
    X = np.array(X, np.float32)
    X = X - X[:, :, : max(1, rate)].mean(2, keepdims=True)          # relative to first second
    s = np.array(s)
    for u in np.unique(s):                                            # per-participant z-score per channel
        m = s == u; X[m] /= (X[m].std(axis=(0, 2), keepdims=True) + 1e-6)
    print(f"{dataset}: windows {len(y)}, pain {int(np.sum(y))}, participants {len(np.unique(s))}, "
          f"channels {channels}, steps {T}", flush=True)
    return X, np.array(y), s
