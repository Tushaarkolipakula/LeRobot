"""pi0.5 policy server (LeRobot 0.7.0) for the SO-101 control panel's Autopilot.

Serves one model at a time from a registry of trained models:

  registry.json = {"models": {"<name>": {"path": "...", "fps": 30, "tasks": ["put the box in the pink tray"],
                                          "calibration": "ours" | "offsets", "note": "..."}},
                   "default": "<name>"}

  "calibration": "ours"    -> trained on data recorded with our calibration: use joint values as they are
  "calibration": "offsets" -> trained with another calibration of the arm: the panel applies measured offsets

HTTP (127.0.0.1 only; the laptop reaches it through: ssh -N -L 8770:127.0.0.1:8770 <gpu-server>)
  GET  /info               loaded model, its tasks, fps, calibration mode
  GET  /models             the registry
  POST /load {"name": ..}  switch model (takes ~1-2 min)
  POST /act  {"state": [6], "images_jpeg_b64": {"wrist": "...", "front": "..."}, "task": "..."}
                           -> {"actions": [[6] x chunk], "infer_ms"}   (old clients: "image_jpeg_b64" = wrist)

  python policy_server.py --registry /path/registry.json [--model NAME] [--port 8770] [--gpu-gib 9.9]
"""
import argparse, base64, gc, io, json, logging, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
from PIL import Image

log = logging.getLogger("policy_server")


class Server:
    def __init__(self, registry_path):
        self.registry_path = Path(registry_path)
        self.lock = threading.Lock()
        self.policy = self.pre = self.post = None
        self.info = {"loaded": None, "loading": None}

    def registry(self):
        return json.loads(self.registry_path.read_text())

    def load(self, name):
        try:
            self._load(name)
        except Exception as e:  # noqa: BLE001  keep serving nothing rather than something wrong
            log.exception("loading %s failed", name)
            self.info = {"loaded": None, "loading": None, "error": f"loading {name} failed: {e}"}

    def _load(self, name):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy
        entry = self.registry()["models"][name]
        path = entry["path"]
        with self.lock:
            self.info = {"loaded": None, "loading": name}
            self.policy = self.pre = self.post = None
            gc.collect(); torch.cuda.empty_cache()
            t = time.time()
            p = Path(path)
            cfg = PreTrainedConfig.from_pretrained(path)
            cfg.pretrained_path, cfg.device = path, "cuda"
            if (p / "adapter_config.json").exists():
                # LoRA checkpoint: load its base model, apply the adapter, merge it in.
                from peft import PeftModel
                base_path = json.loads((p / "adapter_config.json").read_text())["base_model_name_or_path"]
                if not (Path(base_path) / "model.safetensors").exists():
                    raise FileNotFoundError(f"base model of adapter not found: {base_path}")
                base_cfg = PreTrainedConfig.from_pretrained(base_path)
                base_cfg.pretrained_path, base_cfg.device = base_path, "cuda"
                base = PI05Policy.from_pretrained(base_path, config=base_cfg)
                policy = PeftModel.from_pretrained(base, path).merge_and_unload().eval()
            elif (p / "model.safetensors").exists():
                policy = PI05Policy.from_pretrained(path, config=cfg).eval()
            else:  # never serve a randomly initialised model
                raise FileNotFoundError(f"no model.safetensors or adapter in {path}")
            pre, post = make_pre_post_processors(cfg, pretrained_path=path)
            # every camera the model was trained with: observation.images.<camera> -> (h, w)
            images = {k.split(".")[-1]: list(cfg.input_features[k].shape[1:])
                      for k in cfg.input_features if k.startswith("observation.images.")}
            self.policy, self.pre, self.post = policy, pre, post
            self.info = {"loaded": name, "loading": None, "path": path, "cameras": list(images), "image_hw": images,
                         "joints": cfg.action_feature_names, "chunk": cfg.chunk_size, "fps": entry.get("fps", 30),
                         "tasks": entry.get("tasks", []), "calibration": entry.get("calibration", "ours"),
                         "note": entry.get("note", ""), "load_s": round(time.time() - t)}
        log.info("loaded %s in %ss (GPU %.1f GiB)", name, self.info["load_s"], torch.cuda.memory_allocated() / 2**30)

    def act(self, body):
        if self.policy is None:
            raise RuntimeError(f"no model loaded (loading: {self.info.get('loading')})")
        jpegs = dict(body.get("images_jpeg_b64") or {})
        if "image_jpeg_b64" in body:
            jpegs.setdefault("wrist", body["image_jpeg_b64"])
        missing = [c for c in self.info["cameras"] if c not in jpegs]
        if missing:
            raise ValueError(f"model {self.info['loaded']} needs camera(s) {missing}")
        obs = {}
        for cam, (h, w) in self.info["image_hw"].items():
            img = Image.open(io.BytesIO(base64.b64decode(jpegs[cam]))).convert("RGB")
            if img.size != (w, h):
                img = img.resize((w, h))
            obs[f"observation.images.{cam}"] = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()
        state = torch.tensor(body["state"], dtype=torch.float32)
        if state.shape != (len(self.info["joints"]),):
            raise ValueError(f"state must have {len(self.info['joints'])} values")
        obs.update({"observation.state": state, "task": body.get("task", "")})
        with self.lock, torch.no_grad():
            t = time.monotonic()
            chunk = self.post(self.policy.predict_action_chunk(self.pre(obs)))
            torch.cuda.synchronize()
        return {"actions": chunk[0].float().cpu().tolist(), "infer_ms": round((time.monotonic() - t) * 1000),
                "model": self.info["loaded"]}


def cap_gpu(gib):
    """Hard cap on this process's GPU memory, in GiB, so it works the same on a 16, 24 or 48 GB card."""
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(0.95, gib / total))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", required=True)
    ap.add_argument("--model", help="model to load at start (default: the registry's default)")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--gpu-gib", type=float, default=9.9, help="hard cap on this process's GPU memory, GiB")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cap_gpu(a.gpu_gib)
    srv_state = Server(a.registry)
    srv_state.load(a.model or srv_state.registry()["default"])

    class H(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _json(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == "/info":
                self._json(srv_state.info)
            elif self.path == "/models":
                self._json(srv_state.registry())
            else:
                self.send_error(404)

        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if self.path == "/act":
                    return self._json(srv_state.act(body))
                if self.path == "/load":
                    name = body["name"]
                    if name not in srv_state.registry()["models"]:
                        raise ValueError(f"unknown model {name}")
                    threading.Thread(target=srv_state.load, args=(name,), daemon=True).start()
                    return self._json({"ok": True, "loading": name})
                self.send_error(404)
            except Exception as e:  # noqa: BLE001
                log.exception("request failed")
                self._json({"error": str(e)}, 400)

    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    srv.daemon_threads = True
    log.info("listening on 127.0.0.1:%d", a.port)
    srv.serve_forever()


if __name__ == "__main__":
    main()
