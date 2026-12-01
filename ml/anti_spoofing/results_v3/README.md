# anti_spoofing_v3 against v1

Quick CPU run (`finetune_v3.py --epochs 2 --draws 512 --eval-spoof-cap 400`). LCC-FASD dev / evaluation are subsets: every
live image and 400 random spoofs. Each model is read at its own stored threshold (v1 0.0239, v3 0.1227).

| Set | v1 | v3 |
| --- | --- | --- |
| LCC-FASD evaluation (314 live, 400 spoof): AUC / APCER / BPCER | 0.9795 / 5.8 % / 9.2 % | 0.9834 / 5.3 % / 8.3 % |
| LCC-FASD dev (405 live, 400 spoof): AUC | 0.9904 | 0.9891 |
| Kaggle live, 8 held-out people (87 faces): live rejected | 34.5 % | 26.4 % |
| Team live, Minh Thanh (17 faces): live rejected | 70.6 % | 70.6 % |
| Team live, Thuan Minh (24 faces): live rejected | 0 % | 0 % |
| Phone-screen spoofs, a new session (12 faces): accepted | 50 % | 50 % |

Reading: v3 keeps v1's LCC-FASD performance (no loss like v2's AUC 0.872) and rejects fewer live strangers, but it does not
improve the phone-screen spoofs of the new session or Minh Thanh's real faces. The 12 spoof and 17 live faces are very few.
