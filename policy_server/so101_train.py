"""SO-101 task training pipeline (runs on the GPU server, LeRobot 0.7.0).

  build  : recordings (from the control panel) [+ Siddharth's box->tray demos, converted to OUR
           calibration with the measured offsets] -> ONE LeRobot v3.0 dataset, every frame labelled
           with its task sentence.
  train  : fine-tune pi0.5 on that dataset with lerobot-train (frozen vision encoder, action expert only,
           like the box->tray model it starts from).
  register: add the trained model to registry.json, so the panel's Autopilot can load it.
  all    : build -> wait for GPU -> train -> register   (what the laptop's train script runs)

  python so101_train.py all --name v1 --recordings recordings --include-siddharth --offsets offsets.json --steps 20000
"""
import argparse, glob, io, json, os, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np

# Paths on the GPU server (defaults: the lab server; override with environment variables, see setup_server.sh)
HOME = Path(os.environ.get("SO101_HOME", "/mnt/disk2/tushaar/so101_system"))
ENV = Path(os.environ.get("SO101_ENV", "/mnt/disk2/tushaar/envs/lerobot070")) / "bin"
_LAB_BOX = Path("/mnt/disk2/tushaar/box_tray")
_BOX = _LAB_BOX if _LAB_BOX.exists() else HOME / "box_tray"  # setup_server.sh downloads them to HOME/box_tray
SIDDHARTH_DATA = Path(os.environ.get("SO101_BOX_DATA", _BOX / "dataset"))
INIT_MODEL = Path(os.environ.get("SO101_BOX_MODEL", _BOX / "model"))
HF_HOME = os.environ.get("HF_HOME", "/mnt/disk2/tushaar/hf_home")
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
FPS = 30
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


def prepare_init(init, cameras, log):
    """lerobot-train keeps the starting model's list of cameras, so a camera it has never seen would be silently
    ignored. Make a copy of the starting model (same weights, symlinked) whose config lists our cameras."""
    init = Path(init)
    cfg = json.loads((init / "config.json").read_text())
    have = [k.split(".")[-1] for k in cfg["input_features"] if k.startswith("observation.images.")]
    if have == list(cameras):
        return init
    out = HOME / "init_models" / f"{init.parent.name}_{init.name}__{'_'.join(cameras)}"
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


def add_recordings(ds, rec_root, log, cameras, datasets=None):
    from PIL import Image
    n, skipped = 0, []
    for ep_json in recording_episodes(rec_root, datasets):
        m = json.loads(ep_json.read_text())
        name = f"{ep_json.parent.parent.name}/{ep_json.parent.name}"
        if not set(cameras) <= set(episode_cameras(m)):
            skipped.append(name)
            continue
        fr = m["frames"]
        states = np.array([f["state"] for f in fr], np.float32)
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
        log(f"recording {name}: {len(fr)} frames, '{m['task']}'")
    if skipped:
        log(f"SKIPPED {len(skipped)} episodes recorded without camera(s) {cameras} "
            f"(e.g. {', '.join(skipped[:3])}): record them again with all cameras, or train with --cameras wrist")
    return n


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
    n_rec = add_recordings(ds, a.recordings, log, cameras, a.datasets) if a.recordings else 0
    ds.finalize()
    if n_sid + n_rec == 0:
        raise SystemExit("No episodes found")
    info = json.loads((out / "meta/info.json").read_text())
    log(f"dataset {out}: {info['total_episodes']} episodes, {info['total_frames']} frames, {info['total_tasks']} tasks "
        f"(siddharth {n_sid}, recordings {n_rec})")
    return out


def wait_for_gpu(need_gib, log):
    while True:
        free = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True).stdout.split()[0]) / 1024
        if free >= need_gib:
            return
        log(f"waiting for GPU: {free:.1f} GiB free, need {need_gib}")
        time.sleep(300)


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
    init = prepare_init(a.init, cameras, log)
    cmd = [str(ENV / "python"), "-u", str(HOME / "capped_train.py"), f"--policy.path={init}",
           f"--dataset.repo_id=local/so101_{a.name}",
           f"--dataset.root={dataset}", f"--output_dir={run}", f"--job_name=so101_{a.name}", f"--steps={a.steps}",
           f"--batch_size={a.batch_size}", f"--save_freq={a.save_freq}", "--log_freq=100", "--num_workers=8",
           "--policy.push_to_hub=false", "--policy.device=cuda", "--seed=1000",
           "--peft.method_type=LORA", f"--peft.r={a.lora_rank}", f"--peft.lora_alpha={2 * a.lora_rank}",
           f"--peft.target_modules={targets}"]
    log("train: " + " ".join(cmd))
    env = {**os.environ, "HF_HOME": HF_HOME, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
           "GPU_FRACTION": str(a.gpu_fraction)}
    logp = HOME / "logs" / f"train_{a.name}.log"
    with open(logp, "a") as f:
        code = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    if code and a.batch_size > 1 and "OutOfMemoryError" in logp.read_text(errors="ignore")[-20000:]:
        # more cameras = more image tokens = more memory: retry at half the batch
        log(f"out of GPU memory at batch {a.batch_size}: retrying at batch {a.batch_size // 2}")
        cmd = [c if not c.startswith("--batch_size=") else f"--batch_size={a.batch_size // 2}" for c in cmd]
        shutil.move(str(run), str(run) + f".oom_{int(time.time())}")
        with open(logp, "a") as f:
            code = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    if code:
        raise SystemExit(f"lerobot-train failed (exit {code}); see logs/train_{a.name}.log")
    last = run / "checkpoints" / "last" / "pretrained_model"
    if not last.exists():
        raise SystemExit(f"No checkpoint at {last}")
    return last


def register(a, model_dir, dataset, log):
    import pandas as pd
    tasks = sorted(pd.read_parquet(Path(dataset) / "meta/tasks.parquet").reset_index()["task"].tolist())
    reg_path = HOME / "registry.json"
    reg = json.loads(reg_path.read_text())
    info = json.loads((Path(dataset) / "meta/info.json").read_text())
    cameras = [k.split(".")[-1] for k in info["features"] if k.startswith("observation.images.")]
    reg["models"][a.name] = {"path": str(model_dir), "fps": FPS, "tasks": tasks, "calibration": "ours",
                             "cameras": cameras,
                             "note": f"trained {time.strftime('%Y-%m-%d')} on {dataset.name}, {a.steps} steps"}
    reg["default"] = a.name  # the policy server comes back with the new model already loaded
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
    ap.add_argument("--init", default=str(INIT_MODEL), help="model to start from")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--save-freq", type=int, default=5000)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--gpu-fraction", type=float, default=0.52, help="hard cap on the trainer's share of GPU memory")
    ap.add_argument("--gpu-need", type=float, default=12.5, help="GiB of free GPU memory to wait for before training")
    a = ap.parse_args()
    if a.include_siddharth and not a.offsets:
        ap.error("--include-siddharth needs --offsets")
    logf = open(HOME / "logs" / f"pipeline_{a.name}.log", "a")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    dataset = build(a, log) if a.stage in ("build", "all") else HOME / "datasets" / a.name
    if a.stage == "build":
        return
    # The robot's policy server holds ~9.4 GiB: pause it while training, always bring it back after.
    v3_paused = pause_v3(log)
    subprocess.run(["tmux", "kill-session", "-t", "so101_policy"], capture_output=True)
    log("paused the policy server (Autopilot unavailable until training ends)")
    try:
        wait_for_gpu(a.gpu_need, log)
        model = train(a, dataset, log)
        register(a, model, dataset, log)
    finally:
        # restarts itself if it ever exits (it once vanished without an error, leaving the Autopilot with nothing)
        cmd = (f"cd {HOME} && while true; do HF_HOME={HF_HOME} HF_HUB_OFFLINE=1 {ENV}/python -u policy_server.py "
               "--registry registry.json --gpu-fraction 0.42 2>&1 | tee -a logs/policy_server.log; "
               "echo \"$(date) policy server exited: restarting in 30 s (Ctrl+C to stop)\" | tee -a logs/policy_server.log; "
               "sleep 30; done")
        subprocess.run(["tmux", "new-session", "-d", "-s", "so101_policy", cmd])
        log("restarted the policy server")
        if v3_paused:
            resume_v3(log)
    log("DONE: it is loaded on the policy server (in about 2 min): pick it in the Autopilot card")


if __name__ == "__main__":
    main()
