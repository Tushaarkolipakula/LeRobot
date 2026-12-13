"""SO-101 task training pipeline (runs on the GPU server, LeRobot 0.7.0).

  build  : recordings (from the control panel) [+ Siddharth's box->tray demos, converted to OUR
           calibration with the measured offsets] -> ONE LeRobot v3.0 dataset, every frame labelled
           with its task sentence.
  train  : fine-tune pi0.5 on that dataset with lerobot-train (LoRA; the vision encoder stays frozen).
  test   : score the last checkpoints on demos kept out of training (so101_test.py) and keep the best one.
  register: add the trained model to registry.json, so the panel's Autopilot can load it.
  all    : build -> wait for GPU -> train -> test -> register   (what the panel's Train button runs)

  python so101_train.py all --name model_6 --datasets 5_objects                 # the best recipe (defaults)
  python so101_train.py all --name v1 --init fresh --steps 20000 --holdout none # set things by hand
"""
import argparse, glob, io, itertools, json, math, os, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np

# Paths on the GPU server (defaults: the lab server; override with environment variables, see setup_server.sh)
HOME = Path(os.environ.get("SO101_HOME", "/mnt/disk2/tushaar/so101_system"))
ENV = Path(os.environ["SO101_ENV"]) / "bin" if os.environ.get("SO101_ENV") else Path(sys.executable).parent  # the env running this
_LAB_BOX = Path("/mnt/disk2/tushaar/box_tray")
_BOX = _LAB_BOX if _LAB_BOX.exists() else HOME / "box_tray"  # setup_server.sh downloads them to HOME/box_tray
SIDDHARTH_DATA = Path(os.environ.get("SO101_BOX_DATA", _BOX / "dataset"))
INIT_MODEL = Path(os.environ.get("SO101_BOX_MODEL", _BOX / "model"))
_LAB_HF = Path("/mnt/disk2/tushaar/hf_home")
HF_HOME = os.environ.get("HF_HOME") or str(_LAB_HF if _LAB_HF.exists() else HOME / "hf_home")  # setup_server.sh: HOME/hf_home
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
FPS = 30
GLITCH_DEG = 25.0  # a joint reading this far from its neighbours in time is a bus glitch
STILL_DEG, STILL_KEEP = 0.7, 8  # pauses: keep at most this many frames in which nothing moved more than STILL_DEG
LIMP_LEAD = 2  # limp (hand-guided) frames: action = position LIMP_LEAD frames later


def features(cameras):
    names = [f"{j}.pos" for j in JOINTS]
    f = {"observation.state": {"dtype": "float32", "shape": (6,), "names": names},
         "action": {"dtype": "float32", "shape": (6,), "names": names}}
    for cam in cameras:  # wrist (on the gripper) + front (whole table), like LIBERO's wrist + agent view
        f[f"observation.images.{cam}"] = {"dtype": "video", "shape": (480, 640, 3), "names": ["height", "width", "channels"]}
    return f


def episode_cameras(m):
    """Cameras an episode recorded (episodes from before the second camera have only the wrist)."""
    return m.get("cameras") or ["wrist"]


def recording_episodes(rec_root, datasets=None):
    for ep_json in sorted(Path(rec_root).glob("*/episode_*/episode.json")):
        if datasets and ep_json.parent.parent.name not in datasets:
            continue
        yield ep_json


def order_cameras(cams):
    return sorted(set(cams), key=lambda c: (c != "wrist", c != "front", c))


def clean_episode(states):
    """-> (repaired states, frames to keep, number of repaired frames).
    1. A glitch on the motor bus shows as a jump that is gone a few frames later (seen: 2677 deg). One of them is
       enough to ruin the normalization of the whole dataset. Replace it with the values around it.
    2. Hand-guided demos have long pauses, which teach the arm to freeze: keep at most STILL_KEEP frames of each."""
    s, n = states.copy(), len(states)
    med = np.array([np.median(s[max(0, k - 5):k + 6], axis=0) for k in range(n)])
    bad = (np.abs(s - med) > GLITCH_DEG)[:, :5].any(1) | (np.abs(s[:, :5]) > 185).any(1)
    good = np.where(~bad)[0]
    for j in range(s.shape[1]):
        s[bad, j] = np.interp(np.where(bad)[0], good, s[good, j])
    keep, ref, still = [0], s[0], 0
    for k in range(1, n):
        still = still + 1 if np.abs(s[k] - ref).max() < STILL_DEG else 0
        if still == 0:
            ref = s[k]
        if still <= STILL_KEEP:
            keep.append(k)
    return s, keep, int(bad.sum())


def merge_adapter(model_dir, log):
    """A trained model is a small LoRA adapter on top of a base model. To train further from it, merge the two into
    one full model (on the CPU)."""
    import torch
    from peft import PeftModel
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    model_dir = Path(model_dir).resolve()
    out = HOME / "init_models" / f"merged_{model_dir.parents[2].name}_{model_dir.parent.name}"
    if (out / "DONE").exists() and (out / "DONE").stat().st_mtime > (model_dir / "adapter_config.json").stat().st_mtime:
        return out  # merged before (and the model was not retrained under the same name since)
    base_path = json.loads((model_dir / "adapter_config.json").read_text())["base_model_name_or_path"]
    log(f"merging {model_dir} into its base model {base_path}")
    cfg = PreTrainedConfig.from_pretrained(base_path)
    cfg.pretrained_path, cfg.device = base_path, "cpu"
    with torch.no_grad():
        policy = PeftModel.from_pretrained(PI05Policy.from_pretrained(base_path, config=cfg), str(model_dir)).merge_and_unload()
    out.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(out)
    for f in model_dir.iterdir():  # normalization + tokenizer of the trained model
        if f.name.startswith("policy_"):
            shutil.copy(f, out / f.name)
        elif f.name == "tokenizer":
            shutil.copytree(f, out / f.name, dirs_exist_ok=True)
    c = json.loads((model_dir / "config.json").read_text())
    c["use_peft"], c["pretrained_path"] = False, None
    (out / "config.json").write_text(json.dumps(c, indent=4))
    (out / "DONE").touch()
    return out


def prepare_init(init, cameras, log):
    """lerobot-train keeps the starting model's list of cameras, so a camera it has never seen would be silently
    ignored. Make a copy of the starting model (same weights, symlinked) whose config lists our cameras.
    Also: pi0.5 reads the joint angles as text in [-1, 1] and clips the rest. With MEAN_STD everything further than
    one std from the mean is clipped (the tray side!), so scale the state by its range (QUANTILES) instead."""
    init = Path(init)
    cfg = json.loads((init / "config.json").read_text())
    have = [k.split(".")[-1] for k in cfg["input_features"] if k.startswith("observation.images.")]
    if have == list(cameras) and cfg["normalization_mapping"]["STATE"] == "QUANTILES":
        return init
    out = HOME / "init_models" / f"{init.parent.name}_{init.name}__{'_'.join(cameras)}__q"
    cfg["normalization_mapping"]["STATE"] = "QUANTILES"
    out.mkdir(parents=True, exist_ok=True)
    for f in init.iterdir():
        if f.name != "config.json" and not (out / f.name).exists():
            (out / f.name).symlink_to(f.resolve())
    feats = {k: v for k, v in cfg["input_features"].items() if not k.startswith("observation.images.")}
    for cam in cameras:
        feats[f"observation.images.{cam}"] = {"type": "VISUAL", "shape": [3, 480, 640]}
    cfg["input_features"] = feats
    (out / "config.json").write_text(json.dumps(cfg, indent=4))
    log(f"starting model {init} sees {have}; using {out} (same weights) that sees {list(cameras)}")
    return out


def add_siddharth(ds, offsets, log):
    """His 50 demos, re-expressed in our calibration: ours = his - offset."""
    import av, pandas as pd
    from PIL import Image
    off = np.array([offsets[j] for j in JOINTS], dtype=np.float32)
    data = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(SIDDHARTH_DATA / "data/chunk-*/*.parquet")))])
    eps = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(SIDDHARTH_DATA / "meta/episodes/chunk-*/*.parquet")))])
    tasks = pd.read_parquet(SIDDHARTH_DATA / "meta/tasks.parquet").reset_index()
    task_of = dict(zip(tasks["task_index"], tasks["task"]))
    rows = {(int(e), int(f)): (s, a, task_of[int(t)]) for e, f, s, a, t in
            zip(data.episode_index, data.frame_index, data["observation.state"], data["action"], data.task_index)}
    key = "videos/observation.images.wrist/"
    n_eps = 0
    for (chunk, fidx), group in eps.sort_values("episode_index").groupby([key + "chunk_index", key + "file_index"]):
        spans = sorted((float(r[key + "from_timestamp"]), int(r["length"]), int(r["episode_index"])) for _, r in group.iterrows())
        c = av.open(str(SIDDHARTH_DATA / f"videos/observation.images.wrist/chunk-{chunk:03d}/file-{fidx:03d}.mp4"))
        st = c.streams.video[0]
        cur, written = None, 0
        for frame in c.decode(st):
            t = float(frame.pts * st.time_base)
            hit = next(((t0, L, e) for t0, L, e in spans if 0 <= round((t - t0) * FPS) < L), None)
            if hit is None:
                continue
            t0, L, e = hit
            if cur is not None and e != cur:
                ds.save_episode(); n_eps += 1; written = 0
            cur = e
            k = round((t - t0) * FPS)
            if (e, k) not in rows:
                continue
            s, a, task = rows[(e, k)]
            ds.add_frame({"observation.state": (np.asarray(s, np.float32) - off),
                          "action": (np.asarray(a, np.float32) - off),
                          "observation.images.wrist": np.asarray(frame.to_image().convert("RGB")), "task": task})
            written += 1
        if cur is not None and written:
            ds.save_episode(); n_eps += 1
        log(f"siddharth: video file {fidx} done, {n_eps} episodes so far")
    return n_eps


def add_recordings(ds, rec_root, log, cameras, datasets=None, holdout=()):
    from PIL import Image
    n, skipped = 0, []
    for ep_json in recording_episodes(rec_root, datasets):
        m = json.loads(ep_json.read_text())
        name = f"{ep_json.parent.parent.name}/{ep_json.parent.name}"
        if not set(cameras) <= set(episode_cameras(m)):
            skipped.append(name)
            continue
        if name in holdout:
            log(f"recording {name}: left out (for testing, or already learned)")
            continue
        fr = m["frames"]
        states, keep, n_bad = clean_episode(np.array([f["state"] for f in fr], np.float32))
        fr = [fr[k] for k in keep]
        states = states[keep]
        cache = {}  # camera -> (file, image): a camera image repeats over frames until the next one arrived
        for i, f in enumerate(fr):
            files = f.get("imgs") or {"wrist": f["img"]}
            frame = {"observation.state": states[i], "task": m["task"],
                     "action": np.asarray(f["action"], np.float32) if f["action"] is not None
                     else states[min(i + LIMP_LEAD, len(fr) - 1)]}
            for cam in cameras:
                if cache.get(cam, (None,))[0] != files[cam]:
                    img = Image.open(ep_json.parent / files[cam]).convert("RGB").resize((640, 480))
                    cache[cam] = (files[cam], np.asarray(img))
                frame[f"observation.images.{cam}"] = cache[cam][1]
            ds.add_frame(frame)
        ds.save_episode(); n += 1
        log(f"recording {name}: {len(fr)} frames, '{m['task']}' "
            f"({m['n_frames'] - len(fr)} still frames dropped{f', {n_bad} GLITCHED readings repaired' if n_bad else ''})")
    if skipped:
        log(f"SKIPPED {len(skipped)} episodes recorded without camera(s) {cameras} "
            f"(e.g. {', '.join(skipped[:3])}): record them again with all cameras, or train with --cameras wrist")
    return n


def seen_by(model):
    """Demos a registered model has learned from, itself or through the model it started from."""
    f = HOME / "datasets" / model / "so101_split.json"
    return set(json.loads(f.read_text())["seen"]) if f.exists() else set()


def choose_init(a, cameras, tasks, log):
    """-> (folder of the starting model, its registry name or None). auto = our newest model that uses the same cameras
    and already knows one of the tasks (the Autopilot's default model first), else fresh."""
    if a.init not in ("auto", "fresh"):
        reg = json.loads((HOME / "registry.json").read_text())["models"]
        if a.init in reg:
            if (reg[a.init].get("cameras") or ["wrist"]) != list(cameras):
                log(f"note: {a.init} was trained with cameras {reg[a.init].get('cameras') or ['wrist']}, these demos have {cameras}")
            return Path(reg[a.init]["path"]), a.init
        if not Path(a.init).exists():
            raise SystemExit(f"--init: no model '{a.init}'")
        return Path(a.init), None
    if a.init == "auto":
        reg = json.loads((HOME / "registry.json").read_text())
        for name in [reg.get("default"), *reversed(list(reg["models"]))]:
            m = reg["models"].get(name)
            if m and name != a.name and m.get("calibration") == "ours" and (m.get("cameras") or ["wrist"]) == list(cameras) \
                    and set(m["tasks"]) & set(tasks) and Path(m["path"]).exists():
                return Path(m["path"]), name
    return INIT_MODEL, None


def choose_holdout(episodes, seen, share=0.05):
    """episodes {name: task} -> demos to keep out of training, for testing: 5% of each task, spread over the recording
    session. Only demos the starting model has not learned from either, if there are any: otherwise the test is too easy."""
    # Best test: whole layouts the model never saw. They show as runs of demos with every sentence once (all sentences
    # recorded in one layout, then the objects moved). Single demos are easier: near-copies of them are in the training.
    tasks, order, blocks, i = set(episodes.values()), sorted(episodes), [], 0
    while len(tasks) > 1 and i + len(tasks) <= len(order):
        run = order[i:i + len(tasks)]
        if {episodes[n] for n in run} == tasks and not set(run) & seen:
            blocks.append(run); i += len(tasks)
        else:
            i += 1
    if len(blocks) >= 4:
        k = max(1, min(len(blocks) // 4, round(share * len(order) / len(tasks))))
        return [n for j in range(k) for n in blocks[int((j + 0.5) * len(blocks) / k)]]
    out = []
    for task in sorted(set(episodes.values())):
        names = sorted(n for n, t in episodes.items() if t == task)
        if len(names) < 10:
            continue  # every demo counts
        k = min(5, math.ceil(share * len(names)))
        new = [n for n in names if n not in seen]
        pool = new if len(new) >= 2 * k else names
        out += [pool[int((i + 0.5) * len(pool) / k)] for i in range(k)]
    return out


def fit_hours(a, frames, episodes, seen, log):
    """--hours: choose steps and demos so that everything (data, training, test) takes about that long. Every demo that is
    new to the starting model is used, about twice. Those it already learned only refresh its memory: as many as fit,
    spread over the tasks and layouts. -> demos to leave out. Times measured on the lab's RTX 3090 Ti."""
    step_s, demo_s, test_h = (2.2 if len(a.cameras) > 1 else 1.6) * a.batch_size / 6, 17, 0.6
    new = [n for n in episodes if n not in seen]
    old = {t: sorted(n for n in episodes if n in seen and episodes[n] == t) for t in sorted(set(episodes.values()))}

    def steps(n_demos):
        return max(2000, int(((a.hours - test_h) * 3600 - n_demos * demo_s) / step_s))

    keep = [n for names in old.values() for n in names]
    if new:
        for share in (1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3):  # never below 30%: it would start to forget them
            keep = [names[int((i + 0.5) * len(names) / k)] for names in old.values() if names
                    for k in [max(1, round(share * len(names)))] for i in range(k)]
            if steps(len(new) + len(keep)) * a.batch_size >= 2 * 0.9 * sum(frames[n] for n in new + keep):
                break
    a.steps = steps(len(new) + len(keep))
    log(f"{a.hours:g} hours: {a.steps} steps on {len(new)} new demos + {len(keep)} of {sum(map(len, old.values()))} it already knows")
    return sorted(set(episodes) - set(new) - set(keep))


def plan(a, log):
    """Settle cameras, starting model and test demos before the dataset is built."""
    meta = {f"{e.parent.parent.name}/{e.parent.name}": json.loads(e.read_text())
            for e in recording_episodes(a.recordings, a.datasets)}
    a.cameras = order_cameras(a.cameras or [c for m in meta.values() for c in episode_cameras(m)] or ["wrist"])
    eps = {n: m["task"] for n, m in meta.items() if set(a.cameras) <= set(episode_cameras(m))}
    init, a.init_name = choose_init(a, a.cameras, set(eps.values()), log)
    if a.name == a.init_name:
        raise SystemExit(f"'{a.name}' is the model to start from: give the new model another name")
    seen = seen_by(a.init_name) if a.init_name else set()
    if a.holdout == ["auto"]:
        a.holdout = choose_holdout(eps, seen)
    elif a.holdout == ["none"]:
        a.holdout = []
    a.init = str(init)
    a.skip = fit_hours(a, {n: meta[n]["n_frames"] for n in eps}, {n: t for n, t in eps.items() if n not in a.holdout},
                       seen, log) if a.hours else []
    log(f"starting from {a.init_name or 'the original box model'}; {len(eps)} demos, {len(a.holdout)} kept out for testing")
    return {"train": sorted(set(eps) - set(a.holdout) - set(a.skip)), "test": a.holdout, "init": a.init_name,
            "seen": sorted((set(eps) - set(a.holdout)) | seen), "test_is_new": not (set(a.holdout) & seen)}


def build(a, log):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    out = HOME / "datasets" / a.name
    if out.exists():
        shutil.rmtree(out)  # derived data: always rebuilt from recordings
    cameras = a.cameras or order_cameras(c for ep in recording_episodes(a.recordings, a.datasets)
                                         for c in episode_cameras(json.loads(ep.read_text())))
    cameras = order_cameras(cameras or ["wrist"])
    log(f"cameras: {cameras}")
    ds = LeRobotDataset.create(repo_id=f"local/so101_{a.name}", fps=FPS, features=features(cameras), root=out,
                               robot_type="so_follower", use_videos=True)
    use_sid = a.include_siddharth and cameras == ["wrist"]
    if a.include_siddharth and not use_sid:
        log("Siddharth's demos have only the wrist camera: left out of this multi-camera dataset")
    n_sid = add_siddharth(ds, json.loads(Path(a.offsets).read_text())["offsets"], log) if use_sid else 0
    n_rec = add_recordings(ds, a.recordings, log, cameras, a.datasets, {*a.holdout, *a.skip}) if a.recordings else 0
    ds.finalize()
    if n_sid + n_rec == 0:
        raise SystemExit("No episodes found")
    info = json.loads((out / "meta/info.json").read_text())
    log(f"dataset {out}: {info['total_episodes']} episodes, {info['total_frames']} frames, {info['total_tasks']} tasks "
        f"(siddharth {n_sid}, recordings {n_rec})")
    return out


def wait_for_gpu(need_gib, log):
    total = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True).stdout.split()[0]) / 1024
    if total < need_gib:  # it would wait forever
        raise SystemExit(f"this GPU has {total:.0f} GB of memory, training needs {need_gib} GB free: use a 16 GB card or larger")
    for n in itertools.count():
        free = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True).stdout.split()[0]) / 1024
        if free >= need_gib:
            return
        if n % 20 == 1:  # not the first time: a program that was just stopped needs some seconds to free its memory
            log(f"waiting for GPU: {free:.1f} GiB free, need {need_gib}")
        time.sleep(30)


def wait_for_ram(need_gib, log, minutes=30):
    """Loading a model takes ~10 GiB of RAM for a moment; on a full server the system kills it. Wait a while for room."""
    for n in range(minutes * 2):
        free = int(next(x for x in open("/proc/meminfo") if x.startswith("MemAvailable")).split()[1]) / 2**20
        if free >= need_gib:
            return
        if n == 1:
            log(f"waiting for RAM: {free:.1f} GiB free, need {need_gib}")
        time.sleep(30)


def train(a, dataset, log):
    run = HOME / "runs" / a.name
    if run.exists():
        shutil.move(str(run), str(run) + f".old_{int(time.time())}")
    # LoRA on the whole action expert + the language model's attention, like the LIBERO runs:
    # ~1.3 s/step at batch 4 and small enough (<12 GiB, hard-capped) to train next to other GPU jobs.
    targets = (r"(.*\.gemma_expert\..*\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
               r"|.*\.language_model\..*\.self_attn\.(q|v)_proj"
               r"|model\.(action_in_proj|action_out_proj|time_mlp_in|time_mlp_out))")
    info = json.loads((Path(dataset) / "meta/info.json").read_text())
    cameras = [k.split(".")[-1] for k in info["features"] if k.startswith("observation.images.")]
    if not a.steps:  # enough steps to see every frame --passes times
        a.steps = max(2000, math.ceil(a.passes * info["total_frames"] / a.batch_size / 100) * 100)
    a.save_freq = a.save_freq or max(500, math.ceil(a.steps / 8))
    log(f"{a.steps} steps of {a.batch_size} = {a.steps * a.batch_size / info['total_frames']:.1f} passes over {info['total_frames']} frames")
    init = Path(a.init)
    if (init / "adapter_config.json").exists():
        init = merge_adapter(init, log)
    init = prepare_init(init, cameras, log)
    cmd = [str(ENV / "python"), "-u", str(HOME / "capped_train.py"), f"--policy.path={init}",
           f"--dataset.repo_id=local/so101_{a.name}",
           f"--dataset.root={dataset}", f"--output_dir={run}", f"--job_name=so101_{a.name}", f"--steps={a.steps}",
           f"--batch_size={a.batch_size}", f"--save_freq={a.save_freq}", "--log_freq=100", "--num_workers=8",
           "--policy.push_to_hub=false", "--policy.device=cuda", "--seed=1000",
           "--peft.method_type=LORA", f"--peft.r={a.lora_rank}", f"--peft.lora_alpha={2 * a.lora_rank}",
           f"--peft.target_modules={targets}",
           # the learning rate falls over the whole run (the default stops after 30000 steps and crawls from there)
           f"--policy.optimizer_lr={a.lr}", f"--policy.scheduler_decay_steps={a.steps}", f"--policy.scheduler_decay_lr={a.lr / 10}"]
    log("train: " + " ".join(cmd))
    env = {**os.environ, "HF_HOME": HF_HOME, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
           "GPU_GIB": str(a.gpu_gib), "SO101_AUG": "1"}  # vary pictures and sentences (capped_train.py)
    logp = HOME / "logs" / f"train_{a.name}.log"

    def run_cmd(c):
        start = logp.stat().st_size if logp.exists() else 0
        with open(logp, "a") as f:
            code = subprocess.run(c, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        with open(logp, "rb") as f:
            f.seek(start)
            return code, b"OutOfMemoryError" in f.read()[-20000:]

    code, oom = run_cmd(cmd)
    config = run / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
    if code and oom and a.batch_size > 1 and not config.exists():
        # more cameras = more image tokens = more memory: retry with fewer frames per step, but more steps
        old, a.batch_size = a.batch_size, max(1, a.batch_size * 2 // 3)
        a.steps = math.ceil(a.steps * old / a.batch_size)
        a.save_freq = math.ceil(a.steps / 8)
        log(f"out of GPU memory at batch {old}: retrying at batch {a.batch_size}, {a.steps} steps")
        new = {"--batch_size": a.batch_size, "--steps": a.steps, "--save_freq": a.save_freq, "--policy.scheduler_decay_steps": a.steps}
        cmd = [f"{c.split('=')[0]}={new[c.split('=')[0]]}" if c.split("=")[0] in new else c for c in cmd]
        if run.exists():
            shutil.move(str(run), str(run) + f".oom_{int(time.time())}")
        code, oom = run_cmd(cmd)
    for attempt in range(3):  # a long run can be killed halfway: carry on from its last checkpoint
        if not code or not config.exists():
            break
        log(f"training stopped early (exit {code}): carrying on from step {config.parents[1].resolve().name}")
        time.sleep(60)
        wait_for_gpu(a.gpu_need, log)
        code, oom = run_cmd(cmd[:3] + [f"--config_path={config}", "--resume=true"])
    if code:
        raise SystemExit(f"lerobot-train failed (exit {code}); see logs/train_{a.name}.log")
    last = run / "checkpoints" / "last" / "pretrained_model"
    if not last.exists():
        raise SystemExit(f"No checkpoint at {last}")
    return last


def pick_best(a, split, log):
    """Score the last checkpoints, and the model we started from, on the demos kept out of training.
    More steps is not always better: a model can start to memorize its demos. -> (best checkpoint, scores)"""
    last = HOME / "runs" / a.name / "checkpoints" / "last" / "pretrained_model"
    if not split["test"]:
        log("no demos were kept out: using the last checkpoint, untested")
        return last, None
    cands = {d.name: d / "pretrained_model" for d in sorted((HOME / "runs" / a.name / "checkpoints").glob("[0-9]*"))[-4:]}
    reg = json.loads((HOME / "registry.json").read_text())["models"]
    if split["init"] and (reg[split["init"]].get("cameras") or ["wrist"]) == a.cameras:
        cands[split["init"]] = Path(reg[split["init"]]["path"])
    log(f"testing {', '.join(cands)} on {len(split['test'])} demos kept out of training")
    out, scores = HOME / "results" / f"test_{a.name}.json", {}
    out.parent.mkdir(exist_ok=True)
    for k, path in cands.items():  # one process each: loading several models in one process ran the server out of RAM
        for attempt in range(2):
            out.unlink(missing_ok=True)
            wait_for_gpu(10.5, log)
            wait_for_ram(12, log)
            with open(HOME / "logs" / f"test_{a.name}.log", "a") as f:
                code = subprocess.run([str(ENV / "python"), "-u", str(HOME / "so101_test.py"), "--recordings", a.recordings,
                                       "--cameras", *a.cameras, "--episodes", *split["test"], "--out", str(out),
                                       "--checkpoints", f"{k}={path}"],
                                      env={**os.environ, "HF_HOME": HF_HOME, "HF_HUB_OFFLINE": "1"},
                                      stdout=f, stderr=subprocess.STDOUT).returncode
            if not code and out.exists():
                scores.update(json.loads(out.read_text()))
                break
            log(f"testing {k} stopped (exit {code}; see logs/test_{a.name}.log)")
    out.write_text(json.dumps(scores, indent=1))
    if not set(scores) - {split["init"]}:
        log("WARNING: no checkpoint could be tested: using the last one, untested")
        return last, None
    for k, r in scores.items():
        log(f"  {k}: score {r['score']} | path {r['path']} deg | grasp {r['grasp']} deg | right sentence {r['words']}")
    best = min((k for k in scores if k != split["init"]), key=lambda k: scores[k]["score"])
    log(f"best checkpoint: {best}")
    return cands[best], {"best": best, **{k: scores[best][k] for k in ("score", "path", "grasp", "words")},
                         "before": scores.get(split["init"], {}).get("score"), "before_name": split["init"],
                         "tasks": scores[best]["tasks"], "test_is_new": split["test_is_new"]}


def register(a, model_dir, dataset, log, scores=None):
    import pandas as pd
    tasks = sorted(pd.read_parquet(Path(dataset) / "meta/tasks.parquet").reset_index()["task"].tolist())
    reg_path = HOME / "registry.json"
    reg = json.loads(reg_path.read_text())
    info = json.loads((Path(dataset) / "meta/info.json").read_text())
    cameras = [k.split(".")[-1] for k in info["features"] if k.startswith("observation.images.")]
    reg["models"][a.name] = {"path": str(model_dir), "fps": FPS, "tasks": tasks, "calibration": "ours",
                             "cameras": cameras,
                             "note": f"trained {time.strftime('%Y-%m-%d')} on {dataset.name}, {a.steps} steps"}
    if scores:
        reg["models"][a.name]["test"] = scores
    # the policy server comes back with the new model already loaded, unless the one it started from tested better
    if scores and scores["before"] is not None and scores["before"] < scores["score"]:
        log(f"NOTE: {scores['before_name']} still tests better ({scores['before']} < {scores['score']}): it stays the default")
        reg["default"] = scores["before_name"]
    else:
        reg["default"] = a.name
    tmp = reg_path.with_suffix(".tmp"); tmp.write_text(json.dumps(reg, indent=2)); tmp.replace(reg_path)
    log(f"registered model '{a.name}' with tasks {tasks}, cameras {cameras}")


# ---- lab server only: the LIBERO v3 curriculum (tmux pi05_curriculum_v3) is paused while robot training runs.
#      If that tmux session does not exist (any other server), nothing happens. ----
V3_SESSION = "pi05_curriculum_v3"
V3_STATUS = Path("/mnt/disk2/tushaar/pi05_curriculum_v3/status.json")
V3_CMD = ("source .venv-pi05/bin/activate; python -u -m pi05_curriculum_v3.run_pipeline 2>&1 | "
          "tee -a /mnt/disk2/tushaar/pi05_curriculum_v3/pipeline.log; echo PIPELINE EXITED; exec bash")


def pause_v3(log):
    """Stop v3 only while it is still just waiting for the GPU (its data and audit are cached, so a restart
    resumes at the same wait). Never stop it once it trains: then robot training waits for the GPU instead."""
    if subprocess.run(["tmux", "has-session", "-t", V3_SESSION], capture_output=True).returncode:
        return False
    stage = json.loads(V3_STATUS.read_text()).get("stage") if V3_STATUS.exists() else None
    busy = subprocess.run(["pgrep", "-f", "pi05_curriculum_v3.train"], capture_output=True).returncode == 0
    if stage != "waiting_for_gpu" or busy:
        log(f"v3 curriculum is '{stage}', not waiting: left running; robot training waits for the GPU")
        return False
    shutil.copy(V3_STATUS, V3_STATUS.with_name(f"status.before_robot_pause_{int(time.time())}.json"))
    subprocess.run(["tmux", "kill-session", "-t", V3_SESSION], capture_output=True)
    log("paused the v3 curriculum (it was only waiting for the GPU)")
    return True


def resume_v3(log):
    subprocess.run(["tmux", "new-session", "-d", "-s", V3_SESSION, "-c", os.path.expanduser("~/cv_vla"), V3_CMD])
    log("resumed the v3 curriculum (back to waiting for the GPU)")


EVAL_JOB = "pi05_pipeline_official.evaluate"  # lab server only: the LIBERO evaluation


def wait_for_eval(log):
    """Never train next to a running LIBERO evaluation: it would slow it down and could run the server out of RAM."""
    for n in itertools.count():
        if subprocess.run(["pgrep", "-f", EVAL_JOB], capture_output=True).returncode:
            return
        if n % 30 == 0:
            log("waiting for the LIBERO evaluation to finish (the Autopilot still works until then)")
        time.sleep(20)


def gently(fn, *args):
    """Run fn at low CPU priority, so other people's jobs go first. (On Linux this holds for one thread and what it starts.)"""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(1, initializer=os.nice, initargs=(10,)) as pool:
        return pool.submit(fn, *args).result()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["build", "train", "all"])
    ap.add_argument("--name", required=True, help="model/dataset name, e.g. v1")
    ap.add_argument("--recordings", default=str(HOME / "recordings"))
    ap.add_argument("--datasets", nargs="*", help="only these recording folders (default: all)")
    ap.add_argument("--cameras", nargs="*", help="cameras to train with (default: every camera the recordings have; "
                                                   "episodes missing one are skipped)")
    ap.add_argument("--include-siddharth", action="store_true", help="add the 50 box->tray demos (needs --offsets)")
    ap.add_argument("--offsets", help="JSON with {'offsets': {joint: deg}}: his value = ours + offset")
    ap.add_argument("--holdout", nargs="*", default=["auto"], help="demos kept out of training, for testing: auto "
                    "(5%% of each task), none, or names (e.g. 5_objects/episode_000006)")
    ap.add_argument("--init", default="auto", help="model to start from: auto (our newest fitting model), fresh (the original "
                    "box model), a name from the registry, or a folder")
    ap.add_argument("--passes", type=float, default=4, help="how many times to go through all the demos")
    ap.add_argument("--hours", type=float, default=0, help="fit everything into this many hours instead of --passes")
    ap.add_argument("--steps", type=int, default=0, help="fixed number of steps instead of --passes")
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--save-freq", type=int, default=0, help="default: 8 checkpoints")
    ap.add_argument("--lr", type=float, default=5e-5, help="peak learning rate")
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--gpu-gib", type=float, default=12.25, help="hard cap on the trainer's GPU memory, GiB")
    ap.add_argument("--gpu-need", type=float, default=12.5, help="GiB of free GPU memory to wait for before training")
    a = ap.parse_args()
    if a.include_siddharth and not a.offsets:
        ap.error("--include-siddharth needs --offsets")
    logf = open(HOME / "logs" / f"pipeline_{a.name}.log", "a")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    split_file = HOME / "datasets" / a.name / "so101_split.json"
    if a.stage in ("build", "all"):
        split = plan(a, log)
        dataset = gently(build, a, log)
        split_file.write_text(json.dumps(split, indent=1))
    else:
        dataset, split = HOME / "datasets" / a.name, json.loads(split_file.read_text())
        info = json.loads((dataset / "meta/info.json").read_text())
        a.cameras = order_cameras(k.split(".")[-1] for k in info["features"] if k.startswith("observation.images."))
        init, name = choose_init(a, a.cameras, {json.loads((Path(a.recordings) / e / "episode.json").read_text())["task"]
                                               for e in split["train"]}, log)
        a.init, split["init"] = str(init), name
    if a.stage == "build":
        return
    wait_for_eval(log)
    # The robot's policy server holds ~9.4 GiB: pause it while training, always bring it back after.
    v3_paused = pause_v3(log)
    subprocess.run(["tmux", "kill-session", "-t", "so101_policy"], capture_output=True)
    log("paused the policy server (Autopilot unavailable until training ends)")
    try:
        wait_for_gpu(a.gpu_need, log)
        train(a, dataset, log)
        model, scores = pick_best(a, split, log)
        register(a, model, dataset, log, scores)
    finally:
        # restarts itself if it ever exits (it once vanished without an error, leaving the Autopilot with nothing), and
        # waits for room on the GPU first: loading into a full GPU could crash somebody else's job
        room = ("until [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1) -ge 9700 ]; do "
                "echo \"$(date) waiting for 9.7 GB of free GPU memory\"; sleep 10; done; ")
        cmd = (f"cd {HOME} && while true; do {room}HF_HOME={HF_HOME} HF_HUB_OFFLINE=1 {ENV}/python -u policy_server.py "
               "--registry registry.json 2>&1 | tee -a logs/policy_server.log; "
               "echo \"$(date) policy server exited: restarting in 30 s (Ctrl+C to stop)\" | tee -a logs/policy_server.log; "
               "sleep 30; done")
        subprocess.run(["tmux", "new-session", "-d", "-s", "so101_policy", cmd])
        log("restarted the policy server")
        if v3_paused:
            resume_v3(log)
    result = "not tested" if not scores else (
        f"test score {scores['score']:.2f}" + (f" ({scores['before_name']}: {scores['before']:.2f}; lower is better)" if scores["before"] else "")
        + f", grasp within {scores['grasp']:.1f} deg" + (f", follows the sentence {100 * scores['words']:.0f}%" if scores["words"] is not None else ""))
    log(f"DONE: {result}. The policy server is loading the Autopilot's default model (about 2 min)")


if __name__ == "__main__":
    try:
        main()
    except BaseException as e:  # the last line of the pipeline log is what the panel shows
        if "--name" in sys.argv and not (isinstance(e, SystemExit) and not e.code):
            with open(HOME / "logs" / f"pipeline_{sys.argv[sys.argv.index('--name') + 1]}.log", "a") as f:
                f.write(f"{time.strftime('%H:%M:%S')} training failed: {type(e).__name__}: {' '.join(str(e).split())[:200]}\n")
        raise
