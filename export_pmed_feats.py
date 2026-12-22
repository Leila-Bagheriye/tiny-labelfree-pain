# export_pmed_feats.py
import argparse, numpy as np, pandas as pd
from biovid_io import feat13 as eda_features
from wearable_data import load as load_windows
p = argparse.ArgumentParser()
p.add_argument("--sensor", choices=["chest","wrist"], required=True)
p.add_argument("--win", type=float, default=10.0)
p.add_argument("--acc", action="store_true", help="add acc_sd (wrist only)")
p.add_argument("--out", required=True)
a = p.parse_args()
ch  = "Eda_RB" if a.sensor == "chest" else "Eda_E4"
ACC = ["Acc_E4_X", "Acc_E4_Y", "Acc_E4_Z"]          # <- set to the real names from step (a)
chans = [ch] + (ACC if a.acc else [])
W, y, subj = load_windows("pmed_bal", chans, rate=16, win=a.win)
F = np.vstack([eda_features(w[0], 16) for w in W])
df = pd.DataFrame(F, columns=[f"f{i}" for i in range(F.shape[1])])
if a.acc:
    df["acc_sd"] = [np.std(np.linalg.norm(np.stack(w[1:4], 1), axis=1)) for w in W]
df.insert(0, "t", np.arange(len(y))); df.insert(0, "y", y); df.insert(0, "subject", subj)
df.to_csv(a.out, index=False); print(a.sensor, df.shape, round(float(df.y.mean()), 2))
