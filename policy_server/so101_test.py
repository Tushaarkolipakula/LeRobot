"""Score trained models on demos they never trained on (runs on the GPU server). No robot needed.

For every test demo the model is shown the demo's own pictures + joint angles and asked what it would do next:
  path   average distance (deg per joint) between the predicted poses and the path your hand took
  grasp  asked ~1 s before the gripper closes: how close the prediction gets to the real grasp pose (deg per joint)
  words  how often the demo's own sentence gives the closest grasp, out of all sentences (1.0 = always listens)
  score  path + grasp, averaged over the tasks so each object counts the same. Lower is better.

  python so101_test.py --http --episodes 5_objects/episode_000152 ...      # the model the policy server has loaded

Same-scene test: does the sentence decide which object it goes to? Needs demos where every sentence was recorded in each
layout, one layout after the other. From every start picture it asks for every object, several times, and looks whose
hand-guided path (in that layout) the prediction follows. Pure guessing scores 1 / number of sentences.
  python so101_test.py --http --same-scene --episodes 5_objects/episode_000{260..264} 5_objects/episode_000{280..284}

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


def same_scene(act, rec_root, episodes, cameras, draws=5):
    """-> {right: share of predictions that go to the named object, objects: {sentence: share}, went: {asked: {went to: n}}}"""
    demos = [load_demo(rec_root, e) for e in episodes]
    sentences = sorted({m["task"] for _, m, _, _ in demos})
    k = len(sentences)
    layouts = [demos[i:i + k] for i in range(0, len(demos), k)]
    if k < 2 or any({m["task"] for _, m, _, _ in lay} != set(sentences) or len(lay) != k for lay in layouts):
        raise SystemExit("give whole layouts, in recording order: every sentence once per layout")
    went = {t: dict.fromkeys(sentences, 0) for t in sentences}
    for lay in layouts:
        start = [max(3, int(np.argmax(np.abs(s[:, :5] - s[0, :5]).max(1) > 2)) - 2) for _, _, _, s in lay]  # just before it moves
        paths = {m["task"]: s[i:i + 120] for (_, m, _, s), i in zip(lay, start)}
        for (d, _, fr, s), i in zip(lay, start):
            files = fr[i].get("imgs") or {"wrist": fr[i]["img"]}
            img = {c: base64.b64encode((d / files[c]).read_bytes()).decode() for c in cameras}
            for t in sentences:
                for _ in range(draws):  # the model starts from random noise: one answer per question is not enough
                    p = np.asarray(act(s[i].tolist(), img, t), np.float32)[[9, 19, 29, 39, 49]]
                    miss = {u: dist(p, q).min(1).mean() for u, q in paths.items()}
                    went[t][min(miss, key=miss.get)] += 1
    n = draws * len(demos)
    objects = {t: went[t][t] / n for t in sentences}
    return {"right": sum(objects.values()) / k, "objects": objects, "went": went, "layouts": len(layouts), "draws": draws}


def describe(r):
    words = "" if r["words"] is None else f", right sentence {100 * r['words']:.0f}%"
    return f"score {r['score']:.2f} (path {r['path']} deg, grasp {r['grasp']} deg{words})"


def score_checkpoints(checkpoints, rec_root, episodes, cameras, log, gpu_gib=9.9):
    """checkpoints: {label: pretrained_model folder} -> {label: scores}. Loads them one by one on the GPU."""
    import gc, os, torch
    import policy_server
    policy_server.cap_gpu(gpu_gib)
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
    ap.add_argument("--same-scene", action="store_true", help="test if the sentence decides the object (with --http)")
    ap.add_argument("--draws", type=int, default=5, help="same-scene test: how often to ask each question")
    ap.add_argument("--out", help="write the scores here (json)")
    a = ap.parse_args()
    if a.same_scene and not a.http:
        ap.error("--same-scene needs --http: load the model on the policy server first")
    if a.http:
        def act(state, img, sentence):
            req = urllib.request.Request("http://127.0.0.1:8770/act", json.dumps(
                {"state": state, "images_jpeg_b64": img, "task": sentence}).encode(), {"Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(req, timeout=120).read())["actions"]
        if a.same_scene:
            r = same_scene(act, a.recordings, a.episodes, a.cameras, a.draws)
            print(f"goes to the named object {100 * r['right']:.0f}% of the time (guessing: {100 / len(r['objects']):.0f}%), "
                  f"{r['layouts']} layouts, {r['draws']} tries per question")
            for t, v in r["objects"].items():
                print(f"  {t}: {100 * v:.0f}%")
            if a.out:
                Path(a.out).write_text(json.dumps(r, indent=1))
            return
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
