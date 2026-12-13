"""Score trained models on demos they never trained on (runs on the GPU server). No robot needed.

For every test demo the model is shown the demo's own pictures + joint angles and asked what it would do next:
  path   average distance (deg per joint) between the predicted poses and the path your hand took
  grasp  asked ~1 s before the gripper closes: how close the prediction gets to the real grasp pose (deg per joint)
  words  how often the demo's own sentence gives the closest grasp, out of all sentences (1.0 = always listens)
  score  path + grasp, averaged over the tasks so each object counts the same. Lower is better.

  python so101_test.py --http --episodes 5_objects/episode_000152 ...      # the model the policy server has loaded
so101_train.py uses score_checkpoints() to pick the best checkpoint of a run.
"""
import argparse, base64, json, time, urllib.request
from pathlib import Path

import numpy as np

from so101_train import HOME, clean_episode


def load_demo(rec_root, name):
    d = Path(rec_root) / name
    m = json.loads((d / "episode.json").read_text())
    states, keep, _ = clean_episode(np.array([f["state"] for f in m["frames"]], np.float32))
    return d, m, [m["frames"][k] for k in keep], states[keep]


def grasp_frame(s):
    """Frame in which the gripper has closed on the object (opens, then closes by 20%), or None."""
    rest, widest = float(np.median(s[:10, 5])), float(s[:, 5].max())
    if widest - rest < 5:
        return None
    opened = np.where(s[:, 5] > rest + 0.35 * (widest - rest))[0]
    o = int(opened[0])
    peak = o + int(np.argmax(s[o:o + 90, 5]))
    closed = np.where(s[peak:, 5] < 0.8 * s[peak, 5])[0]
    return peak + int(closed[0]) if len(closed) else None


def dist(a, b):
    return np.abs(a[:, None, :5] - b[None, :, :5]).mean(-1)


def evaluate(act, rec_root, episodes, cameras, sentences=None, points=8):
    """act(state, {camera: jpeg base64}, sentence) -> (chunk, 6) actions. -> dict of scores"""
    demos = [load_demo(rec_root, e) for e in episodes]
    sentences = sentences or sorted({m["task"] for _, m, _, _ in demos})
    per = {}  # sentence -> lists
    for d, m, fr, s in demos:
        r = per.setdefault(m["task"], {"path": [], "grasp": [], "words": [], "still": []})

        def ask(i, sentence):
            f = fr[i]
            files = f.get("imgs") or {"wrist": f["img"]}
            img = {c: base64.b64encode((d / files[c]).read_bytes()).decode() for c in cameras}
            return np.asarray(act(s[i].tolist(), img, sentence), np.float32)

        n = len(s)
        if n > 80:
            for i in np.linspace(5, n - 60, points).astype(int):
                ahead = s[i:min(n, i + 120)]
                r["path"].append(dist(ask(i, m["task"])[[9, 19, 29, 39, 49]], ahead).min(1).mean())
        g = grasp_frame(s)
        if g is not None and g > 45:
            for before in (25, 40):
                i = g - before
                miss = {t: float(dist(ask(i, t), s[g:g + 1]).min()) for t in sentences}
                r["grasp"].append(miss[m["task"]])
                r["still"].append(float(np.abs(s[i, :5] - s[g, :5]).mean()))
                if len(sentences) > 1:
                    r["words"].append(min(miss, key=miss.get) == m["task"])
    mean = lambda v: round(float(np.mean(v)), 3) if len(v) else None  # noqa: E731
    tasks = {t: {k: mean(v) for k, v in r.items()} | {"demos": sum(m["task"] == t for _, m, _, _ in demos)}
             for t, r in per.items()}
    out = {k: mean([v[k] for v in tasks.values() if v[k] is not None]) for k in ("path", "grasp", "words", "still")}
    out["score"] = round((out["path"] or 0) + (out["grasp"] or 0), 3)
    return out | {"tasks": tasks}


def describe(r):
    words = "" if r["words"] is None else f", right sentence {100 * r['words']:.0f}%"
    return f"score {r['score']:.2f} (path {r['path']} deg, grasp {r['grasp']} deg{words})"


def score_checkpoints(checkpoints, rec_root, episodes, cameras, log, gpu_fraction=0.42):
    """checkpoints: {label: pretrained_model folder} -> {label: scores}. Loads them one by one on the GPU."""
    import gc, os, torch
    import policy_server
    torch.cuda.set_per_process_memory_fraction(gpu_fraction)
    reg = HOME / "results" / f"test_registry_{os.getpid()}.json"
    reg.parent.mkdir(exist_ok=True)
    reg.write_text(json.dumps({"models": {k: {"path": str(v)} for k, v in checkpoints.items()}}))
    srv, results = policy_server.Server(reg), {}
    try:
        for label in checkpoints:
            t = time.time()
            srv._load(label)

            def act(state, img, sentence):
                torch.manual_seed(0)  # same noise for every checkpoint: a fair comparison
                return srv.act({"state": state, "images_jpeg_b64": img, "task": sentence})["actions"]
            results[label] = evaluate(act, rec_root, episodes, cameras)
            log(f"test {label}: {describe(results[label])} [{time.time() - t:.0f} s]")
    finally:
        reg.unlink(missing_ok=True)
        srv.policy = srv.pre = srv.post = None
        gc.collect(); torch.cuda.empty_cache()
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recordings", default=str(HOME / "recordings"))
    ap.add_argument("--episodes", nargs="+", required=True, help="e.g. 5_objects/episode_000152")
    ap.add_argument("--cameras", nargs="*", default=["wrist", "front"])
    ap.add_argument("--http", action="store_true", help="test the model loaded on the policy server")
    ap.add_argument("--checkpoints", nargs="*", default=[], help="label=folder ... (needs ~9.5 GiB of GPU)")
    ap.add_argument("--out", help="write the scores here (json)")
    a = ap.parse_args()
    if a.http:
        def act(state, img, sentence):
            req = urllib.request.Request("http://127.0.0.1:8770/act", json.dumps(
                {"state": state, "images_jpeg_b64": img, "task": sentence}).encode(), {"Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(req, timeout=120).read())["actions"]
        res = {"loaded": evaluate(act, a.recordings, a.episodes, a.cameras)}
        print(describe(res["loaded"]))
    else:
        res = score_checkpoints(dict(c.split("=", 1) for c in a.checkpoints), a.recordings, a.episodes, a.cameras, print)
    for label, r in res.items():
        for t, v in r["tasks"].items():
            print(f"  {label} {t}: {v}")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
