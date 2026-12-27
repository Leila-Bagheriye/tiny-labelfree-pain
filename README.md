# Tiny, Label-Free and Self-Explaining Pain Detection at the Sensor Edge
Code for Bagheriye & Kwisthout (IEEE IoT-J, under review). Subject-independent
pain detection (BL1 vs PA4) from skin conductance, with label-free causal
normalisation and a 97-parameter additive detector deployed on STM32.
Data: BioVid Part A and PainMonit (PMED) are not included; request access
from their authors.
| Script | Purpose | Paper |
|---|---|---|
| final_detector.py | 12 features, causal normalisation (N, K), GAM / logistic, LOSO | Tables V, VI |
| protocol_test.py, protocol_cnn.py | nested vs subject-mixed tuning | Tables III, IV, S4, S5 |
| gam_faith.py | deletion test | Sec. V-C |
| selective_ltt.py | Learn-then-Test abstention | Table X, Fig. 7 |
| export_onnx.py | feature + detector graphs | Table VII |
| wearable_attn.py | temporal-attention comparison | Suppl. S1 |
export BIOVID_DIR=/path/to/data
Reproduce: pip install -r requirements.txt, then
python3 final_detector.py feat12.csv gam 40
results/ holds the outputs behind every table; benchmarks/ the ST Edge AI reports.
License: see LICENSE.
