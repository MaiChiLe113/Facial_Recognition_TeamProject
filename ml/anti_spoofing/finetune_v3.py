"""Continue training anti_spoofing_v1 on LCC-FASD plus a little own data, and compare it with v1 on independent sets.

    python ml/anti_spoofing/finetune_v3.py --lcc-root <LCC-FASD folder> --own <folder from prepare_own_data.py> \
        --out ml/anti_spoofing/anti_spoofing_v3.pt --results results/antispoof_v3

Why this and not the earlier team fine-tune (finetune_team.py): that one trained on a few dozen photos of one person and
lost the generalisation LCC-FASD gave (LCC-FASD AUC 0.872 against 0.978 for v1; many live faces rejected). Here
  - LCC-FASD stays the main data: every batch draws mostly LCC images, so the model keeps what v1 learned;
  - the own data is small and rarely drawn (--own-live-share / --own-spoof-share): live faces of 22 Kaggle strangers + 3 team
    members, and 14 phone-screen faces;
  - a low learning rate, few epochs and the same frozen blocks as v1;
  - the checkpoint is judged on data the training never saw: LCC-FASD evaluation split, 8 held-out Kaggle people, the real
    faces of two team members, and a new session of phone-screen photos.
The decision threshold is the equal error rate on LCC-FASD dev + the held-out Kaggle people, as for v1.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from data import FaceLivenessDataset, eval_transform, find_split_dir, scan_split, train_transform
from metrics import auc, choose_threshold, predict_scores, rates
from model import build_model, load_checkpoint, save_checkpoint, set_train_mode

HERE = Path(__file__).resolve().parent


def loader(samples, workers, bs=64):
    return DataLoader(FaceLivenessDataset(samples, eval_transform()), batch_size=bs, shuffle=False, num_workers=workers)


def scores_for(model, samples, workers, device):
    y, s = predict_scores(model, loader(samples, workers), device)
    return y, s


def evaluate(path, sets, workers, device):
    """One checkpoint on every evaluation set. Returns a dict of numbers at the checkpoint's own threshold."""
    model, ck = load_checkpoint(path, device)
    thr = float(ck["threshold"])
    out = {"threshold": round(thr, 4)}
    for name, samples in sets.items():
        if not samples:
            continue
        y, s = scores_for(model, samples, workers, device)
        r = rates(y, s, thr)
        row = {"n": len(y), "n_live": int((y == 1).sum()), "n_spoof": int((y == 0).sum())}
        if row["n_live"] and row["n_spoof"]:
            row.update(auc=round(auc(y, s), 4), apcer=round(r["apcer"], 4), bpcer=round(r["bpcer"], 4))
        elif row["n_live"]:
            row["live_rejected"] = round(float((s[y == 1] < thr).mean()), 4)
        else:
            row["spoof_accepted"] = round(float((s[y == 0] >= thr).mean()), 4)
        out[name] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lcc-root", default=None, help="LCC-FASD folder (optional with --eval-only)")
    ap.add_argument("--own", required=True)
    ap.add_argument("--init", default=str(HERE / "anti_spoofing_v1.pt"))
    ap.add_argument("--out", default=str(HERE / "anti_spoofing_v3.pt"))
    ap.add_argument("--results", default="results/antispoof_v3")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--draws", type=int, default=4000, help="images drawn per epoch")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--freeze-until", type=int, default=14)
    ap.add_argument("--own-live-share", type=float, default=0.25, help="share of live draws taken from the own live faces")
    ap.add_argument("--own-spoof-share", type=float, default=0.03, help="share of spoof draws taken from the own spoofs")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="debug: cap images per LCC split")
    ap.add_argument("--eval-spoof-cap", type=int, default=0,
                    help="quick run: keep all live images of the LCC dev / evaluation splits but at most this many spoofs")
    ap.add_argument("--eval-only", action="store_true", help="only compare the checkpoints given in --compare")
    ap.add_argument("--compare", nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    own, res = Path(a.own), Path(a.results)
    res.mkdir(parents=True, exist_ok=True)

    def lcc(keys):
        d = find_split_dir(a.lcc_root, keys) if a.lcc_root else None
        s = scan_split(d) if d else []
        if a.limit:
            random.Random(0).shuffle(s); s = s[:a.limit]
        print(keys, "->", d, len(s))
        return s

    def cap(samples):
        if not a.eval_spoof_cap:
            return samples
        live = [x for x in samples if x[1] == 1]
        spoof = [x for x in samples if x[1] == 0]
        random.Random(0).shuffle(spoof)
        return live + spoof[:a.eval_spoof_cap]

    lcc_train, lcc_dev, lcc_eval = lcc(("train",)), cap(lcc(("dev", "val"))), cap(lcc(("eval", "test")))
    own_train, own_dev = scan_split(own / "train"), scan_split(own / "dev")
    sets = {"LCC-FASD evaluation": lcc_eval, "LCC-FASD dev": lcc_dev,
            "Kaggle live, held-out people": own_dev}
    for person in sorted(p.name for p in (own / "test_live").iterdir() if p.is_dir()):
        sets[f"team live: {person}"] = [(str(q), 1) for q in (own / "test_live" / person).glob("*.jpg")]   # folder name has no real/live key
    sets["phone-screen spoofs, new session"] = [(str(q), 0) for q in (own / "test_spoof").glob("*.jpg")]

    device_workers = a.workers
    if not a.eval_only:
        train_s = lcc_train + own_train
        is_own = np.array([False] * len(lcc_train) + [True] * len(own_train))
        y = np.array([lab for _, lab in train_s])
        w = np.zeros(len(train_s))
        for lab, share in ((1, a.own_live_share), (0, a.own_spoof_share)):
            own_idx, base_idx = np.where((y == lab) & is_own)[0], np.where((y == lab) & ~is_own)[0]
            w[own_idx] = 0.5 * share / max(1, len(own_idx))
            w[base_idx] = 0.5 * (1 - share) / max(1, len(base_idx))
        print(f"train: {len(train_s)} images | own live {int(((y == 1) & is_own).sum())}, own spoof {int(((y == 0) & is_own).sum())}")
        sampler = WeightedRandomSampler(w, num_samples=a.draws, replacement=True)
        train_dl = DataLoader(FaceLivenessDataset(train_s, train_transform()), batch_size=a.batch_size, sampler=sampler,
                              num_workers=a.workers, drop_last=True)
        dev_s = lcc_dev + own_dev
        dev_dl = loader(dev_s, a.workers)

        model, ck = load_checkpoint(a.init, device)
        for i, block in enumerate(model.features):
            for p in block.parameters():
                p.requires_grad = i >= a.freeze_until
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
        loss_fn = nn.BCEWithLogitsLoss()
        best_auc, best_state, history = -1.0, None, []
        yd0, sd0 = predict_scores(model, dev_dl, device)
        print(f"start (v1): dev AUC {auc(yd0, sd0):.4f}")
        for epoch in range(1, a.epochs + 1):
            t0 = time.time(); tot = n = 0
            set_train_mode(model, a.freeze_until)
            for x, yb in train_dl:
                x, yb = x.to(device), yb.float().to(device)
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(x).squeeze(1), yb)
                loss.backward(); opt.step()
                tot += loss.item() * len(yb); n += len(yb)
            sched.step()
            yd, sd = predict_scores(model, dev_dl, device)
            d_auc = auc(yd, sd)
            history.append({"epoch": epoch, "train_loss": tot / n, "dev_auc": d_auc})
            print(f"epoch {epoch}/{a.epochs} loss {tot / n:.4f} dev AUC {d_auc:.4f} ({time.time() - t0:.0f}s)", flush=True)
            if d_auc > best_auc:
                best_auc, best_state = d_auc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        yd, sd = predict_scores(model, dev_dl, device)
        thr = choose_threshold(yd, sd, "eer")
        print(f"best dev AUC {best_auc:.4f}; EER threshold {thr:.4f}")
        save_checkpoint(a.out, model, thr, {"dev_auc": best_auc, "threshold_mode": "eer", "init": Path(a.init).name,
                                             "freeze_until": a.freeze_until, "epochs": a.epochs, "lr": a.lr,
                                             "draws": a.draws, "own_live_share": a.own_live_share,
                                             "own_spoof_share": a.own_spoof_share, "n_train": len(train_s)})
        (res / "history.json").write_text(json.dumps(history, indent=2))
        compare = [a.init, a.out] + a.compare
    else:
        compare = a.compare

    report = {}
    for path in compare:
        print("evaluating", path, flush=True)
        report[Path(path).name] = evaluate(path, sets, device_workers, device)
    (res / "comparison.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
