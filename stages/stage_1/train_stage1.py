# -*- coding: utf-8 -*-
"""Retrain the Stage-1 wall segmenter on the official CubiCasa5K splits (R1 M10, M11; decision D5).

Same network as the deployed checkpoint (stages/stage_1/stage_1.py): U-Net with a MiT-B4 encoder and scSE decoder
attention, one output channel (wall), 512 x 512 input. The checkpoint it writes is a plain state_dict in the deployed
format, so stage_1.py loads it unchanged.

Data and labels
  CubiCasa5K, official train.txt / val.txt / test.txt (4,199 / 399 / 399 folders). Input image F1_scaled.png.
  Ground truth: the polygons of every <g class="Wall"> in model.svg, with the full SVG transform chain, filled.
  This is the label definition used for the published Stage-1 numbers (release/analysis/eval_cubicasa.py), and it is
  the CubiCasa5K convention: a wall polygon runs through the doors and windows set in it.
  --label wall_minus_openings clears the polygons of every <g class="Door ..."> and <g class="Window ..."> from that
  mask, so that openings are gaps, as Stage 3 expects (it detects openings as gaps of >= 0.40 m in the wall mask).
  The deployed checkpoint is trained with this label. The sample gate below is computed on the full wall mask, so both
  labels use the same samples.
  A sample is used only if it passes the same geometric gate as the evaluation: >= 500 wall pixels, <= 2% of the
  polygon vertices outside the image, wall area 0.5-45% of the image. Every excluded folder is listed with its reason
  in the manifest (answers R1 m17 for the test split).
  Training selects the checkpoint on val only; test is scored once, at the end.

Subcommands
  prepare  parse the SVGs once, write 512 x 512 image/mask pairs and a manifest per split to --cache
  train    train, select on val micro IoU at the deployment threshold, then score the best checkpoint on test
  eval     score any checkpoint (e.g. the published one) on a split with the paper protocol and the deployment protocol

Typical use (GPU machine, from the repository root):
  python stages/stage_1/train_stage1.py prepare --root <path>/cubicasa5k --cache runs/stage1_cache_mo --label wall_minus_openings --jobs 8
  python stages/stage_1/train_stage1.py train   --root <path>/cubicasa5k --cache runs/stage1_cache_mo --out runs/stage1_mo_s0 --seed 0
  python stages/stage_1/train_stage1.py eval    --root <path>/cubicasa5k --weights stages/stage_1/mitunet_finetune_a6_mit_b4_tversky_8864_28E.pth --out runs/stage1_published
See stages/stage_1/RETRAIN.md.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import platform
import random
import re
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from xml.dom import minidom

import cv2
import numpy as np

log = logging.getLogger("stage1")

# ----------------------------------------------------------------------------- constants
SIZE = 512                               # network input, as deployed
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DEPLOY_THR = 0.4                         # stage_1.py PROB_THRESHOLD
EVAL_THRS = (0.4, 0.5)
MIN_WALL_PX, MAX_OVERFLOW, AREA_LO, AREA_HI = 500, 0.02, 0.005, 0.45   # gate of eval_cubicasa.py
SPLITS = ("train", "val", "test")
LABELS = ("wall", "wall_minus_openings")
OPENING_CLASSES = ("Door", "Window")
I3 = np.eye(3, dtype=np.float64)


# ----------------------------------------------------------------------------- CubiCasa5K labels
def parse_transform(t: str) -> np.ndarray:
    M = I3.copy()
    for name, args in re.findall(r"(matrix|translate|scale|rotate)\s*\(([^)]*)\)", t):
        v = [float(x) for x in re.split(r"[,\s]+", args.strip()) if x]
        m = I3.copy()
        if name == "matrix" and len(v) == 6:
            m = np.array([[v[0], v[2], v[4]], [v[1], v[3], v[5]], [0, 0, 1]])
        elif name == "translate":
            m = np.array([[1, 0, v[0]], [0, 1, v[1] if len(v) > 1 else 0], [0, 0, 1]])
        elif name == "scale":
            sx = v[0]; sy = v[1] if len(v) > 1 else v[0]
            m = np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1]])
        elif name == "rotate":
            a = np.deg2rad(v[0]); c, s = np.cos(a), np.sin(a)
            m = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            if len(v) == 3:   # rotate(a, cx, cy)
                cx, cy = v[1], v[2]
                m = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]]) @ m @ np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]])
        M = M @ m
    return M


def _elem_matrix(node) -> np.ndarray:
    chain, n = [], node
    while n is not None and getattr(n, "nodeType", None) == 1:
        t = n.getAttribute("transform")
        if t:
            chain.append(t)
        n = n.parentNode
    M = I3.copy()
    for t in reversed(chain):
        M = M @ parse_transform(t)
    return M


def class_polygons(doc, classes) -> list[np.ndarray]:
    """The polygon that is a direct child of every <g> whose first class word is in `classes`, in image coordinates
    (full transform chain). Doors and windows are children of their wall group and carry their own footprint polygon."""
    out = []
    for g in doc.getElementsByTagName("g"):
        cls = g.getAttribute("class").split()
        if not cls or cls[0] not in classes:
            continue
        poly = next((ch for ch in g.childNodes if getattr(ch, "tagName", None) == "polygon"), None)
        if poly is None:
            continue
        pts = [tuple(map(float, p.split(","))) for p in poly.getAttribute("points").strip().split() if "," in p]
        if len(pts) < 3:
            continue
        P = np.array([[x, y, 1.0] for x, y in pts]).T
        out.append(((_elem_matrix(g) @ P)[:2].T).astype(np.float32))
    return out


def wall_polygons(svg_path: str, doc=None) -> list[np.ndarray]:
    """Wall polygons of every floor in image coordinates (F1_scaled.png shows all floors of the sheet)."""
    return class_polygons(doc or minidom.parse(svg_path), ("Wall",))


def load_sample(root: str, rel: str, label: str = "wall"):
    """Returns (image_bgr, full-resolution wall mask uint8 0/255, info). image/mask are None if the sample is excluded;
    info['reason'] then says why."""
    d = os.path.join(root, *rel.split("/"))
    info = dict(id=rel, used=False, reason="")
    img = cv2.imread(os.path.join(d, "F1_scaled.png"))
    if img is None:
        info["reason"] = "no F1_scaled.png"; return None, None, info
    H, W = img.shape[:2]; info.update(H=H, W=W)
    try:
        doc = minidom.parse(os.path.join(d, "model.svg"))
        polys = wall_polygons("", doc)
        openings = class_polygons(doc, OPENING_CLASSES) if label == "wall_minus_openings" else []
    except Exception as e:  # noqa: BLE001
        info["reason"] = f"svg parse error: {e!r}"[:200]; return None, None, info
    if not polys:
        info["reason"] = "no wall polygons"; return None, None, info
    gt = np.zeros((H, W), np.uint8)
    for p in polys:
        cv2.fillPoly(gt, [np.round(p).astype(np.int32)], 255)
    n_px = int((gt > 0).sum()); info["wall_px"] = n_px
    if n_px < MIN_WALL_PX:
        info["reason"] = f"< {MIN_WALL_PX} wall pixels"; return None, None, info
    allp = np.concatenate(polys, axis=0)
    inside = float(((allp[:, 0] >= 0) & (allp[:, 0] < W) & (allp[:, 1] >= 0) & (allp[:, 1] < H)).mean())
    area = n_px / float(H * W); info.update(inside=round(inside, 4), area_frac=round(area, 4))
    if 1.0 - inside > MAX_OVERFLOW:
        info["reason"] = "walls outside the image"; return None, None, info
    if not AREA_LO <= area <= AREA_HI:
        info["reason"] = f"wall area fraction {area:.3f} outside [{AREA_LO}, {AREA_HI}]"; return None, None, info
    if openings:
        for p in openings:
            cv2.fillPoly(gt, [np.round(p).astype(np.int32)], 0)
        info.update(n_openings=len(openings), label_px=int((gt > 0).sum()))
    info["used"] = True
    return img, gt, info


def read_split(root: str, split: str) -> list[str]:
    return [l.strip().strip("/") for l in open(os.path.join(root, f"{split}.txt")) if l.strip()]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _safe(rel: str) -> str:
    return rel.replace("/", "__")


# ----------------------------------------------------------------------------- prepare
def _prep_one(job):
    root, cache, split, rel, label = job
    img, gt, info = load_sample(root, rel, label)
    if img is not None:
        # same resize as deployment (albumentations Resize = bilinear) and evaluation (mask: nearest)
        cv2.imwrite(os.path.join(cache, split, "img", _safe(rel) + ".png"),
                    cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR))
        cv2.imwrite(os.path.join(cache, split, "mask", _safe(rel) + ".png"),
                    cv2.resize(gt, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST))
    return info


def cmd_prepare(a):
    for split in a.splits:
        for sub in ("img", "mask"):
            os.makedirs(os.path.join(a.cache, split, sub), exist_ok=True)
        ids = read_split(a.root, split)
        if a.limit:
            ids = ids[:a.limit]
        t0 = time.time()
        with Pool(a.jobs) as pool:
            infos = pool.map(_prep_one, [(a.root, a.cache, split, r, a.label) for r in ids], chunksize=8)
        man = dict(split=split, label=a.label, split_file_sha256=sha256(os.path.join(a.root, f"{split}.txt")),
                   n_listed=len(ids), n_used=sum(i["used"] for i in infos),
                   gate=dict(min_wall_px=MIN_WALL_PX, max_overflow=MAX_OVERFLOW, area=[AREA_LO, AREA_HI]),
                   excluded=[i for i in infos if not i["used"]], samples=infos)
        json.dump(man, open(os.path.join(a.cache, f"manifest_{split}.json"), "w"), indent=1)
        print(f"{split}: {man['n_used']}/{len(ids)} used, {len(man['excluded'])} excluded "
              f"({time.time() - t0:.0f}s)", flush=True)
        for e in man["excluded"]:
            print(f"   excluded {e['id']}: {e['reason']}")


# ----------------------------------------------------------------------------- model / data (torch imported lazily)
def build_model(encoder_weights=None):
    """Exactly the deployed construction (stage_1.py): the MiT-B4 encoder is taken from a Segformer so the state_dict
    keys match the published checkpoint. encoder_weights='imagenet' initialises it from ImageNet."""
    import segmentation_models_pytorch as smp
    aux = smp.Segformer(encoder_name="mit_b4", encoder_weights=encoder_weights)
    model = smp.Unet(encoder_name="mit_b4", encoder_weights=None, in_channels=3, classes=1,
                     decoder_attention_type="scse")
    model.encoder = aux.encoder
    return model


def transforms(train: bool, resize: bool = False):
    """resize=True: full-size drawing -> 512 x 512 exactly as stage_1.py does (albumentations Resize, bilinear).
    The cached training pairs are already 512 x 512."""
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    aug = [A.Resize(SIZE, SIZE)] if resize else []
    if train:
        aug += [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.5),
               A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), rotate=(-10, 10),
                        border_mode=cv2.BORDER_CONSTANT, fill=255, fill_mask=0, p=0.4),
               A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.0, p=0.4),
               # scanned / photocopied drawings (R2 #4: noisier plans)
               A.OneOf([A.GaussianBlur(blur_limit=(3, 5)), A.ImageCompression(quality_range=(40, 95)),
                        A.GaussNoise(std_range=(0.02, 0.06))], p=0.3)]
    return A.Compose(aug + [A.Normalize(mean=MEAN, std=STD), ToTensorV2()])


class CachedSet:
    """512 x 512 pairs written by `prepare` (torch Dataset protocol; top level so DataLoader workers can pickle it)."""

    def __init__(self, cache: str, split: str, train: bool, limit: int = 0):
        man = json.load(open(os.path.join(cache, f"manifest_{split}.json")))
        self.ids = [s["id"] for s in man["samples"] if s["used"]]
        if limit:
            self.ids = self.ids[:limit]
        self.cache, self.split, self.tf = cache, split, transforms(train)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        n = _safe(self.ids[i]) + ".png"
        img = cv2.cvtColor(cv2.imread(os.path.join(self.cache, self.split, "img", n)), cv2.COLOR_BGR2RGB)
        m = cv2.imread(os.path.join(self.cache, self.split, "mask", n), cv2.IMREAD_GRAYSCALE)
        o = self.tf(image=img, mask=m)
        return o["image"], (o["mask"].float() / 255.0).unsqueeze(0)


def loss_fn(logits, t, alpha=0.3, beta=0.7, smooth=1.0):
    """Tversky (alpha 0.3, beta 0.7) + 0.5 BCE, the loss named in the published checkpoint (and finetune_stage1)."""
    import torch.nn.functional as F
    import torch
    p = torch.sigmoid(logits.float()).flatten(1); y = t.flatten(1)
    tp = (p * y).sum(1); fp = (p * (1 - y)).sum(1); fn = ((1 - p) * y).sum(1)
    tv = 1 - (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)
    return tv.mean() + 0.5 * F.binary_cross_entropy_with_logits(logits.float(), t)


class Counts:
    """Micro (pooled pixel counts) and per-image Dice / IoU at several thresholds."""

    def __init__(self, thrs=EVAL_THRS):
        self.thrs = tuple(thrs); self.acc = {t: np.zeros(3) for t in self.thrs}; self.per = {t: [] for t in self.thrs}

    def add(self, prob: np.ndarray, gt: np.ndarray):
        for t in self.thrs:
            pr = prob > t
            tp = float((pr & gt).sum()); fp = float((pr & ~gt).sum()); fn = float((~pr & gt).sum())
            self.acc[t] += (tp, fp, fn)
            self.per[t].append(((2 * tp + 1) / (2 * tp + fp + fn + 1), (tp + 1) / (tp + fp + fn + 1)))

    def result(self):
        r = {}
        for t in self.thrs:
            TP, FP, FN = self.acc[t]; pi = self.per[t]
            r[str(t)] = dict(micro_dice=round((2 * TP + 1) / (2 * TP + FP + FN + 1), 4),
                             micro_iou=round((TP + 1) / (TP + FP + FN + 1), 4),
                             per_image_mean_dice=round(float(np.mean([x[0] for x in pi])), 4) if pi else None,
                             per_image_mean_iou=round(float(np.mean([x[1] for x in pi])), 4) if pi else None,
                             n=len(pi))
        return r


def _predict(model, x, device, amp):
    import torch
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
        return torch.sigmoid(model(x.to(device)).float())


def validate(model, loader, device, amp):
    model.eval(); c = Counts()
    for x, y in loader:
        prob = _predict(model, x, device, amp).cpu().numpy()[:, 0]
        for k in range(prob.shape[0]):
            c.add(prob[k], y[k, 0].numpy() > 0.5)
    return c.result()


# ----------------------------------------------------------------------------- environment record
def environment():
    import torch, segmentation_models_pytorch as smp, albumentations as A
    e = dict(python=sys.version.split()[0], platform=platform.platform(), torch=torch.__version__, smp=smp.__version__,
             albumentations=A.__version__, opencv=cv2.__version__, numpy=np.__version__,
             cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version() if torch.cuda.is_available() else None,
             gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    try:
        repo = Path(__file__).resolve().parents[2]
        e["git_commit"] = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True,
                                         text=True, timeout=10).stdout.strip() or None
        e["git_dirty"] = bool(subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True,
                                             text=True, timeout=10).stdout.strip())
    except Exception:  # noqa: BLE001
        e["git_commit"] = None
    return e


def seed_everything(seed: int, deterministic: bool):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.benchmark = not deterministic
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)


def _worker_init(wid):
    import torch
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s + wid); random.seed(s + wid)


# ----------------------------------------------------------------------------- train
def cmd_train(a):
    import torch
    from torch.utils.data import DataLoader
    os.makedirs(a.out, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(os.path.join(a.out, "train.log")), logging.StreamHandler()])
    seed_everything(a.seed, a.deterministic)
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.startswith("cuda") and not a.no_amp

    tr = CachedSet(a.cache, "train", True, a.limit)
    va = CachedSet(a.cache, "val", False, a.limit)
    g = torch.Generator(); g.manual_seed(a.seed)
    dl_tr = DataLoader(tr, batch_size=a.batch_size, shuffle=True, drop_last=True, num_workers=a.workers,
                       pin_memory=amp, worker_init_fn=_worker_init, generator=g, persistent_workers=a.workers > 0)
    dl_va = DataLoader(va, batch_size=a.batch_size, shuffle=False, num_workers=a.workers, pin_memory=amp,
                       persistent_workers=a.workers > 0)

    model = build_model(None if a.encoder_weights == "none" else a.encoder_weights).to(device)
    enc = [p for p in model.encoder.parameters()]
    enc_ids = {id(p) for p in enc}
    dec = [p for p in model.parameters() if id(p) not in enc_ids]
    opt = torch.optim.AdamW([dict(params=enc, lr=a.lr * a.encoder_lr_mult), dict(params=dec, lr=a.lr)],
                            weight_decay=a.weight_decay)
    steps_per_epoch = max(1, len(dl_tr) // a.accum); total = steps_per_epoch * a.epochs
    warm = steps_per_epoch * a.warmup_epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    cfg = dict(args=vars(a), device=device, amp=amp, n_train=len(tr), n_val=len(va), steps_per_epoch=steps_per_epoch,
               select="val micro IoU at threshold %.2f (deployment)" % DEPLOY_THR, environment=environment(),
               manifests={s: {k: v for k, v in json.load(open(os.path.join(a.cache, f"manifest_{s}.json"))).items()
                              if k in ("label", "n_listed", "n_used", "split_file_sha256", "gate")} for s in SPLITS
                          if os.path.exists(os.path.join(a.cache, f"manifest_{s}.json"))})
    cfg["label"] = json.load(open(os.path.join(a.cache, "manifest_train.json"))).get("label", "wall")
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1, default=str)
    log.info("label %s", cfg["label"])
    log.info("train %d / val %d samples, %s, amp=%s, %d steps/epoch", len(tr), len(va), device, amp, steps_per_epoch)

    start, best, bad, hist = 1, -1.0, 0, []
    state_p = os.path.join(a.out, "state.pt")
    if a.resume and os.path.exists(state_p):
        st = torch.load(state_p, map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"]); start, best, bad, hist = st["epoch"] + 1, st["best"], st["bad"], st["hist"]
        # map_location=device moves the saved CPU generator state to the GPU; set_rng_state needs a CPU ByteTensor
        torch.set_rng_state(st["rng_torch"].cpu()); np.random.set_state(st["rng_np"]); random.setstate(st["rng_py"])
        log.info("resumed after epoch %d (best val IoU %.4f)", st["epoch"], best)

    for ep in range(start, a.epochs + 1):
        model.train(); t0 = time.time(); run, nb = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for k, (x, y) in enumerate(dl_tr):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss = loss_fn(logits, y) / a.accum
            scaler.scale(loss).backward()
            if (k + 1) % a.accum == 0:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
            run += loss.item() * a.accum; nb += 1
        v = validate(model, dl_va, device, amp)
        iou = v[str(DEPLOY_THR)]["micro_iou"]
        row = dict(epoch=ep, train_loss=round(run / max(nb, 1), 5), lr=opt.param_groups[1]["lr"],
                   **{f"val_{m}@{t}": v[t][m] for t in v for m in ("micro_iou", "micro_dice", "per_image_mean_iou")},
                   seconds=round(time.time() - t0, 1))
        hist.append(row)
        improved = iou > best
        if improved:
            best, bad = iou, 0
            torch.save(model.state_dict(), os.path.join(a.out, "best.pth"))
        else:
            bad += 1
        torch.save(model.state_dict(), os.path.join(a.out, "last.pth"))
        log.info("ep %3d  loss %.4f  val IoU@%.1f %.4f  Dice %.4f%s  [%.0fs]", ep, row["train_loss"], DEPLOY_THR, iou,
                 v[str(DEPLOY_THR)]["micro_dice"], "  *best" if improved else "", row["seconds"])
        with open(os.path.join(a.out, "history.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(hist[0])); w.writeheader(); w.writerows(hist)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), epoch=ep, best=best, bad=bad, hist=hist,
                        rng_torch=torch.get_rng_state(), rng_np=np.random.get_state(), rng_py=random.getstate()),
                   state_p + ".tmp")
        os.replace(state_p + ".tmp", state_p)
        if a.patience and bad >= a.patience:
            log.info("early stop: no val improvement for %d epochs", a.patience); break

    best_p = os.path.join(a.out, "best.pth")
    summary = dict(best_val_micro_iou=best, best_epoch=max(hist, key=lambda r: r[f"val_micro_iou@{DEPLOY_THR}"])["epoch"],
                   epochs_run=len(hist), best_sha256=sha256(best_p))
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    log.info("best val micro IoU %.4f at epoch %d; best.pth sha256 %s", best, summary["best_epoch"], summary["best_sha256"])
    if not a.no_test:
        a.weights, a.split, a.label = best_p, "test", cfg["label"]
        cmd_eval(a, device=device)


# ----------------------------------------------------------------------------- eval
def cmd_eval(a, device=None):
    """Two protocols on the full split (labels re-parsed from the SVGs, not from the cache):
      paper      prediction and ground truth at 512 x 512 (release/analysis/eval_cubicasa.py)
      deployment prediction thresholded at 0.4 and upsampled (nearest) to the image size, scored against the
                 full-resolution mask (release/analysis/eval_cubicasa_deployed.py, variant A = the mask Stage 2 uses)"""
    import torch
    device = device or a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.startswith("cuda") and not getattr(a, "no_amp", False)
    os.makedirs(a.out, exist_ok=True)
    model = build_model(None).to(device)
    model.load_state_dict(torch.load(a.weights, map_location=device, weights_only=True)); model.eval()
    tf = transforms(False, resize=True)
    ids = read_split(a.root, a.split)
    if getattr(a, "limit", 0):
        ids = ids[:a.limit]
    paper, deploy, excluded, per = Counts(), Counts((DEPLOY_THR,)), [], []
    t0 = time.time()
    for k, rel in enumerate(ids):
        img, gt, info = load_sample(a.root, rel, getattr(a, "label", "wall"))
        if img is None:
            excluded.append(info); continue
        H, W = gt.shape
        x = tf(image=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))["image"].unsqueeze(0)
        prob = _predict(model, x, device, amp).cpu().numpy()[0, 0]
        g512 = cv2.resize(gt, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST) > 127
        paper.add(prob, g512)
        full = cv2.resize((prob > DEPLOY_THR).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        deploy.add(full.astype(np.float32), gt > 0)
        per.append(dict(id=rel, iou_512_at_0_4=paper.per[DEPLOY_THR][-1][1], iou_full_at_0_4=deploy.per[DEPLOY_THR][-1][1]))
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(ids)} ({time.time() - t0:.0f}s)", flush=True)
    res = dict(weights=os.path.abspath(a.weights), weights_sha256=sha256(a.weights), split=a.split,
               label=getattr(a, "label", "wall"),
               split_file_sha256=sha256(os.path.join(a.root, f"{a.split}.txt")), n_listed=len(ids),
               n_used=len(per), excluded=excluded, paper_protocol_512=paper.result(),
               deployment_protocol_full_res=deploy.result(), environment=environment())
    p = os.path.join(a.out, f"eval_{a.split}.json")
    json.dump(res, open(p, "w"), indent=1, default=str)
    with open(os.path.join(a.out, f"eval_{a.split}_per_image.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per[0]) if per else ["id"]); w.writeheader(); w.writerows(per)
    print(json.dumps({k: res[k] for k in ("split", "label", "n_listed", "n_used", "paper_protocol_512",
                                           "deployment_protocol_full_res")}, indent=1))
    print(f"excluded {len(excluded)}: " + "; ".join(f"{e['id']} ({e['reason']})" for e in excluded))
    print(f"-> {p}")


# ----------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="parse SVG labels once and cache 512 px pairs")
    p.add_argument("--root", required=True, help="CubiCasa5K folder that holds train.txt / val.txt / test.txt")
    p.add_argument("--cache", required=True)
    p.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--limit", type=int, default=0, help="only the first N folders per split (smoke test)")
    p.add_argument("--label", default="wall", choices=LABELS,
                   help="wall: CubiCasa5K wall polygons (through openings); wall_minus_openings: doors and windows cleared")

    p = sub.add_parser("train", help="train on train, select on val, score on test")
    p.add_argument("--root", required=True); p.add_argument("--cache", required=True); p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--accum", type=int, default=1, help="gradient accumulation steps (effective batch = batch-size x accum)")
    p.add_argument("--lr", type=float, default=2e-4, help="decoder learning rate")
    p.add_argument("--encoder-lr-mult", type=float, default=0.5, help="encoder learning rate = lr x this")
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--patience", type=int, default=15, help="early stop after this many epochs without val gain (0 = off)")
    p.add_argument("--encoder-weights", default="imagenet", choices=["imagenet", "none"],
                   help="MiT-B4 initialisation; 'imagenet' downloads the smp weights on first use")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default=None)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--deterministic", action="store_true", help="deterministic cuDNN kernels (slower)")
    p.add_argument("--resume", action="store_true", help="continue from <out>/state.pt")
    p.add_argument("--no-test", action="store_true", help="skip the final test-split evaluation")
    p.add_argument("--limit", type=int, default=0, help="use only the first N samples per split (smoke test)")

    p = sub.add_parser("eval", help="score a checkpoint on a split (paper and deployment protocols)")
    p.add_argument("--root", required=True); p.add_argument("--weights", required=True); p.add_argument("--out", required=True)
    p.add_argument("--split", default="test", choices=SPLITS)
    p.add_argument("--label", default="wall", choices=LABELS, help="ground truth to score against (see prepare)")
    p.add_argument("--device", default=None)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--limit", type=int, default=0)

    a = ap.parse_args(argv)
    {"prepare": cmd_prepare, "train": cmd_train, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
