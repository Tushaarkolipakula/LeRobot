"""Wrist-camera image -> joint angles (in the calibration the dataset was recorded with).

Used to find the per-joint offset between that calibration and ours:
offset = predicted_angles(image from OUR arm) - our_reading, median over many frames.

  python pose_regressor.py train --dataset DIR --out pose_regressor.pt
  python pose_regressor.py estimate --model pose_regressor.pt --samples DIR   (DIR: *.jpg + samples.json)
"""
import argparse, glob, io, json, os, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
H, W = 168, 224


def to_tensor(rgb_uint8):  # HWC uint8 -> CHW float, ImageNet-normalised
    x = torch.from_numpy(rgb_uint8).permute(2, 0, 1).float() / 255
    m = torch.tensor([0.485, 0.456, 0.406])[:, None, None]; s = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return (x - m) / s


def build():
    import torchvision
    net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = nn.Linear(512, len(JOINTS))
    return net


def load_dataset(root, stride):
    import av, pandas as pd
    from PIL import Image
    root = Path(root)
    data = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(root / "data/chunk-*/*.parquet")))])
    eps = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(root / "meta/episodes/chunk-*/*.parquet")))])
    key = "videos/observation.images.wrist/"
    state = {(int(e), int(f)): s for e, f, s in zip(data.episode_index, data.frame_index, data["observation.state"])}
    imgs, ys, epi = [], [], []
    for (chunk, fidx), group in eps.groupby([key + "chunk_index", key + "file_index"]):
        spans = [(float(r[key + "from_timestamp"]), int(r["length"]), int(r["episode_index"])) for _, r in group.iterrows()]
        c = av.open(str(root / f"videos/observation.images.wrist/chunk-{chunk:03d}/file-{fidx:03d}.mp4"))
        st = c.streams.video[0]
        n = 0
        for frame in c.decode(st):
            t = float(frame.pts * st.time_base)
            for t0, length, e in spans:
                k = round((t - t0) * 30)
                if 0 <= k < length:
                    if k % stride == 0 and (e, k) in state:
                        imgs.append(np.asarray(frame.to_image().resize((W, H), Image.BILINEAR)))
                        ys.append(np.asarray(state[(e, k)], dtype=np.float32)); epi.append(e)
                    break
            n += 1
        print(f"decoded file {fidx}: {n} frames, samples so far {len(imgs)}", flush=True)
    return np.stack(imgs), np.stack(ys), np.array(epi)


def train(a):
    torch.cuda.set_per_process_memory_fraction(a.gpu_fraction)
    X, Y, E = load_dataset(a.dataset, a.stride)
    mean, std = Y.mean(0), Y.std(0) + 1e-6
    val_eps = set(np.unique(E)[:: 10].tolist())  # every 10th episode held out
    tr = np.array([e not in val_eps for e in E]); va = ~tr
    print(f"train {tr.sum()} val {va.sum()} (episodes {sorted(val_eps)})", flush=True)
    net = build().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    steps = int(a.epochs * (tr.sum() // a.bs)); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps)
    Yn = torch.from_numpy((Y - mean) / std)
    idx_tr, idx_va = np.where(tr)[0], np.where(va)[0]
    rng = np.random.default_rng(0)

    def batch(ids, aug):
        x = torch.stack([to_tensor(X[i]) for i in ids])
        if aug:  # mild brightness/contrast jitter: lighting differs between sessions
            x = x * (1 + 0.2 * (torch.rand(len(ids), 1, 1, 1) - 0.5)) + 0.2 * (torch.rand(len(ids), 1, 1, 1) - 0.5)
        return x.cuda(non_blocking=True), Yn[ids].cuda()

    for ep in range(a.epochs):
        net.train(); rng.shuffle(idx_tr); t = time.time(); tot = 0
        for b in range(len(idx_tr) // a.bs):
            x, y = batch(idx_tr[b * a.bs:(b + 1) * a.bs], True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = nn.functional.smooth_l1_loss(net(x).float(), y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item()
        net.eval(); preds = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for b in range(0, len(idx_va), 128):
                preds.append(net(batch(idx_va[b:b + 128], False)[0]).float().cpu().numpy())
        mae = np.abs(np.concatenate(preds) * std + mean - Y[idx_va]).mean(0)
        print(json.dumps({"epoch": ep + 1, "train_loss": round(tot / (len(idx_tr) // a.bs), 4), "sec": round(time.time() - t),
                          "val_mae_deg": dict(zip(JOINTS, np.round(mae, 2).tolist()))}), flush=True)
    torch.save({"state_dict": net.state_dict(), "mean": mean, "std": std, "val_mae": mae.tolist()}, a.out)
    print("saved", a.out)


def estimate(a):
    from PIL import Image
    ck = torch.load(a.model, map_location="cpu", weights_only=False)
    net = build(); net.load_state_dict(ck["state_dict"]); net.eval()
    dev = "cuda" if torch.cuda.is_available() and a.gpu_fraction > 0 else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.gpu_fraction)
    net.to(dev)
    samples = json.loads((Path(a.samples) / "samples.json").read_text())
    diffs, rows = [], []
    for s in samples:
        img = np.asarray(Image.open(Path(a.samples) / s["image"]).convert("RGB").resize((W, H), Image.BILINEAR))
        with torch.no_grad():
            p = net(to_tensor(img)[None].to(dev)).float().cpu().numpy()[0] * ck["std"] + ck["mean"]
        ours = np.array([s["present"][j] for j in JOINTS])
        diffs.append(p - ours); rows.append({"pred": p.round(1).tolist(), "ours": ours.round(1).tolist()})
    d = np.stack(diffs)
    med, q1, q3 = np.median(d, 0), np.percentile(d, 25, 0), np.percentile(d, 75, 0)
    res = {"n": len(d), "offsets": dict(zip(JOINTS, np.round(med, 1).tolist())),
           "spread_iqr": dict(zip(JOINTS, np.round(q3 - q1, 1).tolist())), "val_mae": dict(zip(JOINTS, np.round(ck["val_mae"], 1).tolist()))}
    print(json.dumps(res, indent=1))
    (Path(a.samples) / "offsets_estimate.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--dataset", required=True); t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=8); t.add_argument("--bs", type=int, default=64)
    t.add_argument("--stride", type=int, default=2); t.add_argument("--gpu-fraction", type=float, default=0.3)
    e = sub.add_parser("estimate"); e.add_argument("--model", required=True); e.add_argument("--samples", required=True)
    e.add_argument("--gpu-fraction", type=float, default=0.0)
    a = ap.parse_args()
    if os.path.isdir("/mnt/disk2/tushaar"):  # lab server: keep caches off the full root disk
        os.environ.setdefault("TORCH_HOME", "/mnt/disk2/tushaar/torch_home")
    train(a) if a.cmd == "train" else estimate(a)
