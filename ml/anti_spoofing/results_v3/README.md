# anti_spoofing_v3 against v1

`anti_spoofing_v3.pt`: v1 continued with `finetune_v3.py --epochs 5 --draws 1024 --lr 1e-4 --own-spoof-share 0.08 --eval-spoof-cap 400`
(about 15 minutes of CPU training, best epoch = 1 by dev AUC). "v3 quick" is the earlier 2-epoch run (3 % own spoofs).
LCC-FASD dev / evaluation are subsets: every live image and 400 random spoofs. Each model is read at its own stored
threshold (v1 0.0239, v3 quick 0.1227, v3 0.809).

| Set | v1 | v3 quick | v3 |
| --- | --- | --- | --- |
| LCC-FASD evaluation (314 live, 400 spoof): AUC | 0.9795 | 0.9834 | 0.9826 |
| ... APCER / BPCER | 5.8 % / 9.2 % | 5.3 % / 8.3 % | 2.8 % / 8.9 % |
| LCC-FASD dev (405 live, 400 spoof): AUC | 0.9904 | 0.9891 | 0.9828 |
| Kaggle live, 8 held-out people (87): live rejected | 34.5 % | 26.4 % | 23.0 % |
| Team live, Minh Thanh (17): live rejected | 70.6 % | 70.6 % | 94.1 % |
| Team live, Thuan Minh (24): live rejected | 0 % | 0 % | 4.2 % |
| Phone-screen spoofs, a new session (12): accepted | 50 % | 50 % | 33 % |

Threshold-free, on the same held-out data (AUC of live faces against the 12 new-session phone spoofs):

| Live faces | v1 | v3 quick | v3 |
| --- | --- | --- | --- |
| Kaggle held-out people | 0.652 | 0.712 | 0.822 |
| Thuan Minh | 0.882 | 0.906 | 0.913 |
| Minh Thanh | 0.500 | 0.500 | 0.529 |

Reading: v3 ranks the new-session phone spoofs below live faces better than v1 (0.65 to 0.82 on the Kaggle people) and keeps the
LCC-FASD evaluation AUC (0.9826 against 0.9795), so it does not lose generalisation the way v2 did (0.872). Two things are
still wrong: its stored threshold (0.809, the EER on LCC-FASD dev + Kaggle people) is high and rejects 94 % of Minh Thanh's real
faces, and LCC-FASD dev AUC is lower than v1's (0.9828 against 0.9904). No model separates Minh Thanh's webcam faces from the
spoofs (AUC about 0.5): his photos need to be in the training data. Only 12 spoof and 17 live faces here: treat as indicative.

The app has loaded v3 by default since 2026-12-01, with these two limitations still open.
