"""lerobot-train with a hard cap on this process's GPU memory (so it can never squeeze other GPU jobs), and with
SO101_AUG=1 two kinds of variation, so the model learns the objects and the sentence instead of memorizing the demos:
  pictures   light and colour change on every camera. The front view is also cropped/turned a little, so a slightly
             moved camera is fine (not the wrist view: there the position in the picture IS the aim of the gripper)
  sentences  3 of 10 frames say the task in other words ("grab the tape" for "pick up the tape")
"""
import os, random, re, sys

PICK = ["pick up", "grab", "take", "lift", "get", "lift up", "pick"]
FIX = {"blackk": "black"}  # typing mistakes in recorded sentences: the model learns both spellings


def reword(task, p=0.3):
    if random.random() >= p:
        return task
    out = re.sub(r"^(pick up|grab|take|lift)\b", lambda m: random.choice(PICK), task.strip(), flags=re.I)
    if random.random() < 0.5:
        for wrong, right in FIX.items():
            out = re.sub(rf"\b{wrong}\b", right, out)
    return out


def install_augmentation():
    import torch
    from torchvision.transforms import v2
    from torchvision.transforms.v2 import functional as F
    from lerobot.datasets import dataset_reader as reader
    colour = v2.ColorJitter(brightness=(0.7, 1.3), contrast=(0.75, 1.25), saturation=(0.7, 1.3), hue=(-0.03, 0.03))

    def move(img):
        h, w = img.shape[-2:]
        img = F.rotate(img, random.uniform(-3, 3), interpolation=F.InterpolationMode.BILINEAR)
        z = random.uniform(0.92, 0.98)
        ch, cw = int(h * z), int(w * z)
        return F.resized_crop(img, random.randint(0, h - ch), random.randint(0, w - cw), ch, cw, [h, w], antialias=True)

    def vary(item, _transforms, camera_keys, depth_keys):
        for key in camera_keys:
            if key in depth_keys or not isinstance(item[key], torch.Tensor):
                continue
            img = colour(item[key])
            if not key.endswith(".wrist") and random.random() < 0.7:
                img = move(img)
            item[key] = img

    plain = reader.task_name
    reader.apply_rgb_transforms = vary
    reader.task_name = lambda tasks, index: reword(plain(tasks, index))
    print("SO101_AUG: varying pictures and sentences", flush=True)


if __name__ == "__main__":
    import torch
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(0.95, float(os.environ.get("GPU_GIB", "12.25")) / total))
    if os.environ.get("SO101_AUG") == "1":
        install_augmentation()
    from lerobot.scripts.lerobot_train import main
    sys.exit(main())
