"""Training and evaluation loop shared by orca.train and orca.evaluate."""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from orca.config import resolve_path
from orca.data.augment import build_transform
from orca.data.datasets import ImageDataset, PKSampler, augmented_dataset, concat_labels
from orca.features import cached_features, concat_features, embed_cached, load_concat
from orca.losses import PAIR_LOSSES, build_loss
from orca.metrics import evaluate_scores, flatten, metrics_from_predictions
from orca.models.backbones import build_backbone
from orca.models.embedder import Embedder
from orca.retrieval import EmbeddingIndex


# ----------------------------------------------------------------------------- utils
def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(cfg) -> torch.device:
    if cfg["device"] == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(cfg["device"])


def unwrap(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


def cpu_state(module: nn.Module) -> dict:
    # deep copy: state_dict().copy() would keep references to the live tensors
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def model_state(model: nn.Module) -> dict:
    """State to keep/save. A frozen backbone (trainable_blocks 0) is left out: it is the
    pretrained weights, rebuilt by build_model, so checkpoints hold only the trained parts."""
    state = cpu_state(model)
    if getattr(model, "trainable_blocks", -1) == 0:
        state = {k: v for k, v in state.items() if not k.startswith("backbone.")}
    return state


def load_model_state(model: nn.Module, state: dict) -> None:
    """Load a state saved by model_state (with or without the frozen backbone)."""
    if any(k.startswith("backbone.") for k in state):
        model.load_state_dict(state)
        return
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad = [k for k in missing if not k.startswith("backbone.")] + list(unexpected)
    if bad:
        raise RuntimeError(f"checkpoint does not match the model: {bad[:5]}")


def split_queries(queries: pd.DataFrame, cfg) -> tuple[pd.DataFrame | None, pd.DataFrame]:
    """Return (selection set, report set) split by scene, per cfg['selection']."""
    if cfg["selection"] == "holdout":
        ids = np.array(sorted(queries["image_id"].unique()))
        rng = np.random.default_rng(cfg["holdout_seed"])
        rng.shuffle(ids)
        n_sel = int(round(len(ids) * cfg["holdout_fraction"]))
        sel_ids = set(ids[:n_sel].tolist())
        sel = queries[queries["image_id"].isin(sel_ids)].reset_index(drop=True)
        rep = queries[~queries["image_id"].isin(sel_ids)].reset_index(drop=True)
        return (rep, sel) if cfg.get("holdout_fold", 0) == 1 else (sel, rep)
    if cfg["selection"] == "valid_best":
        return queries, queries
    return None, queries


# ----------------------------------------------------------------------------- model
def build_model(cfg, num_classes: int):
    backbone = build_backbone(cfg["backbone"], cfg["pretrained"], cfg["img_size"])
    model = Embedder(backbone, cfg["embedding_dim"], cfg["pooling"], cfg["adapter"],
                     cfg["adapter_ratio"], cfg["trainable_blocks"])
    head = build_loss(cfg, model.dim, num_classes)
    return model, head


def load_init_checkpoint(model, head, cfg, seed: int) -> str:
    """LP-FT: start from a stage 2/3 checkpoint (same pooling/adapter/projection)."""
    path = resolve_path(str(cfg["init_checkpoint"]).replace("{seed}", str(seed)))
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    load_model_state(model, ckpt["model"])
    if head is not None and ckpt.get("head"):
        try:
            head.load_state_dict(ckpt["head"])
        except RuntimeError:
            print(f"[init] head in {path.name} does not match loss {cfg['loss']!r}; head starts fresh")
    return str(path)


@torch.no_grad()
def extract(model, dataset, cfg, device, desc="embed"):
    model.eval()
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=False,
                        num_workers=cfg["num_workers"], pin_memory=device.type == "cuda")
    embs, labels = [], []
    use_amp = cfg["amp"] and device.type == "cuda"
    for imgs, labs in tqdm(loader, desc=desc, leave=False):
        with torch.autocast(device_type=device.type, enabled=use_amp):
            e = model(imgs.to(device, torch.float))
        embs.append(e.float().cpu().numpy())
        labels.append(labs.numpy())
    return np.concatenate(embs), np.concatenate(labels)


class Evaluator:
    """Builds the augmented DB once per call and scores one or more query sets."""

    def __init__(self, data: dict, cfg: dict, device):
        self.data, self.cfg, self.device = data, cfg, device
        self.num_classes = len(data["class_names"])
        self._feats = {}  # feature_cache: stored backbone features, kept in memory between evaluations

    def _embed(self, model, dataset, name: str, rng_seed):
        cfg = self.cfg
        if not cfg["feature_cache"]:
            return extract(model, dataset, cfg, self.device, f"embed {name}")
        m = unwrap(model)
        key = (name, rng_seed)
        if key not in self._feats:
            self._feats[key] = cached_features(m, dataset, cfg, self.device, rng_seed,
                                               f"features {name}")
        return embed_cached(m, self._feats[key], cfg, self.device)

    def queries(self) -> pd.DataFrame:
        return self.data["regions" if self.cfg["eval_protocol"] == "region" else "scenes"]

    def run(self, model, query_sets: dict[str, pd.DataFrame], methods, seed: int):
        cfg, m = self.cfg, unwrap(model)
        mean, std = m.backbone.mean, m.backbone.std
        # the DB uses random augmentations: fix the RNG so every evaluation sees the same DB
        rng_state = (random.getstate(), np.random.get_state(), torch.get_rng_state())
        db_src = self.data["train"]
        if self.data.get("extra_db") is not None:  # grouped_kfold: held-out products onboarded by reference only
            db_src = pd.concat([db_src, self.data["extra_db"]], ignore_index=True)
        db = augmented_dataset(db_src, cfg["db_augs"], cfg["img_size"], mean, std,
                               cfg["downscale_range"], cfg["resize_mode"], cfg["db_scales"],
                               seed=seed * 1000)
        if cfg["feature_cache"]:
            # a DB of "original" crops (at any db_scales) has no random draws: share it across seeds
            random_db = any(a != "original" for a in cfg["db_augs"])
            db_emb, db_lab = self._embed(model, db, "DB", seed if random_db else None)
        else:
            seed_everything(seed)
            db_emb, db_lab = extract(model, db, cfg, self.device, "embed DB")
        random.setstate(rng_state[0]); np.random.set_state(rng_state[1]); torch.set_rng_state(rng_state[2])

        index = EmbeddingIndex(db_emb, db_lab, self.num_classes, cfg["center_features"])
        tf_name = "query" if cfg["eval_protocol"] == "region" else "legacy_scene"
        tf = build_transform(tf_name, cfg["img_size"], mean, std, resize_mode=cfg["resize_mode"])
        results = {}
        for set_name, q in query_sets.items():
            q_emb, _ = self._embed(model, ImageDataset(q["path"], q["label"], tf), set_name, None)
            for method in methods:
                scores = index.scores(q_emb, method, cfg["search_k"])
                results[(set_name, method)] = evaluate_scores(
                    scores, q, cfg["size_bins"], cfg["shot_bins"], self.data["class_names"])
        return results


# ----------------------------------------------------------------------------- training
def _optimizer(model: Embedder, head, cfg):
    groups = []
    bb = [p for p in model.backbone.parameters() if p.requires_grad]
    if bb:
        groups.append({"params": bb, "lr": cfg["lr"]})
    rest = model.head_parameters() + list(head.parameters())
    if rest:
        groups.append({"params": rest, "lr": cfg["head_lr"]})
    if not groups:
        raise ValueError("Nothing to train: backbone frozen and no adapter/projection/loss parameters "
                         "(set embedding_dim, adapter: weight or trainable_blocks)")
    return torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])


def _scheduler(opt, cfg):
    if cfg["scheduler"] == "cosine_restart":
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=cfg["restart_period"])
    if cfg["scheduler"] == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg["epochs"]))
    return None


def _image_train_batches(data, cfg, device, seed, mean, std):
    """Normal path: images through the full model every epoch."""
    train_ds = augmented_dataset(data["train"], cfg["train_augs"], cfg["img_size"], mean, std,
                                 cfg["downscale_range"], cfg["resize_mode"], seed=seed * 1000 + 500)
    common = dict(num_workers=cfg["num_workers"], pin_memory=device.type == "cuda")
    if cfg["loss"] in PAIR_LOSSES:
        sampler = PKSampler(concat_labels(train_ds), cfg["batch_size"], cfg["pk_k"], seed)
        loader = DataLoader(train_ds, batch_sampler=sampler, **common)
    else:
        g = torch.Generator()
        g.manual_seed(seed)
        loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                            drop_last=True, generator=g, **common)

    def batches(epoch):
        for imgs, labels in loader:
            yield imgs.to(device, torch.float), labels
    return batches


def _cached_train_batches(model, data, cfg, device, seed):
    """feature_cache path: stored backbone features of feature_cache_views draws per augmentation."""
    mean, std = model.backbone.mean, model.backbone.std
    # full patch tokens (adapter on patches) are large: keep only the current view in memory
    lazy = model.needs_patches
    views = []
    for v in range(int(cfg["feature_cache_views"])):
        parts = []
        for j, name in enumerate(cfg["train_augs"]):
            # "original" is deterministic: one draw serves every view
            vs = None if name == "original" else 1000 + v
            ds = augmented_dataset(data["train"], [name], cfg["img_size"], mean, std,
                                   cfg["downscale_range"], cfg["resize_mode"],
                                   seed=None if vs is None else vs * 1000 + j)
            parts.append(cached_features(model, ds, cfg, device, vs, f"features {name} view {v}",
                                         load=not lazy))
        views.append(parts if lazy else concat_features(parts))
    current = {"v": None, "f": None}

    def view(v):
        if not lazy:
            return views[v]
        if current["v"] != v:
            current["f"] = None  # free the previous view before loading the next one
            current["f"] = load_concat(views[v])
            current["v"] = v
        return current["f"]

    labels_np = view(0)["label"].numpy()
    pair = cfg["loss"] in PAIR_LOSSES
    sampler = PKSampler(labels_np, cfg["batch_size"], cfg["pk_k"], seed) if pair else None
    g = torch.Generator()
    g.manual_seed(seed)
    bs = cfg["batch_size"]

    def batches(epoch):
        f = view((epoch - 1) % len(views))
        if pair:
            index_batches = list(sampler)
        else:
            perm = torch.randperm(len(labels_np), generator=g)
            index_batches = [perm[i:i + bs] for i in range(0, len(perm) - bs + 1, bs)]
        for idx in index_batches:
            idx = torch.as_tensor(idx)
            yield ({k: v[idx].to(device) for k, v in f.items() if k != "label"}, f["label"][idx])
    return batches


def train_holdout_split(data: dict, cfg: dict) -> tuple[dict, pd.DataFrame]:
    """Selection set taken from the reference (training) images: one image per class that has at
    least two references (9 of 110 classes have one image and stay in training only). The held-out
    images leave both the training set and the reference DB, so they are unseen by the identifier.
    The split is fixed by holdout_seed and written to outputs/selection/train_holdout.csv."""
    train = data["train"].reset_index(drop=True)
    rng = np.random.default_rng(cfg["holdout_seed"])
    counts = train["label"].value_counts()
    hold_idx = sorted(int(rng.choice(grp.index.to_numpy()))
                      for _, grp in train.groupby("label") if counts[grp["label"].iloc[0]] >= 2)
    hold = train.loc[hold_idx].copy().reset_index(drop=True)
    fit = train.drop(index=hold_idx).reset_index(drop=True)
    hold["box_size"] = np.sqrt(hold["box_w"] * hold["box_h"])
    hold["shots"] = hold["label"].map(counts)  # references per class, the same bins as validation
    out_dir = resolve_path(cfg["output_dir"]) / "selection"
    out_dir.mkdir(parents=True, exist_ok=True)
    hold[["path", "label", "class_name", "image_id", "ann_id", "src_file"]].to_csv(
        out_dir / "train_holdout.csv", index=False, encoding="utf-8")
    return {**data, "train": fit}, hold


def grouped_kfold_split(data: dict, cfg: dict) -> tuple[dict, pd.DataFrame]:
    """Product-level k-fold for selection. Products (classes with >= 2 references; 9 single-image
    classes are never held out) are dealt at random into group_folds folds. In fold k the products
    of that fold leave training: one random reference per product goes to the DB only (onboarded,
    never trained on), and their remaining references are the selection queries. All other
    references train and fill the DB as usual. Fixed by holdout_seed; written per fold."""
    train = data["train"].reset_index(drop=True)
    rng = np.random.default_rng(cfg["holdout_seed"])
    counts = train["label"].value_counts()
    multi = np.array(sorted(int(c) for c in counts.index[counts >= 2]))
    n_folds, k = int(cfg["group_folds"]), int(cfg["group_fold"])
    held = {int(c) for c in rng.permutation(multi)[k::n_folds]}
    is_held = train["label"].isin(held)
    refs, queries = [], []
    for _, grp in train[is_held].groupby("label"):
        idx = grp.index.to_numpy()
        pick = int(rng.choice(idx))
        refs.append(pick)
        queries.extend(int(i) for i in idx if i != pick)
    hold = train.loc[queries].copy().reset_index(drop=True)
    hold["box_size"] = np.sqrt(hold["box_w"] * hold["box_h"])
    hold["shots"] = hold["label"].map(counts)
    out_dir = resolve_path(cfg["output_dir"]) / "selection"
    out_dir.mkdir(parents=True, exist_ok=True)
    hold[["path", "label", "class_name", "image_id", "ann_id", "src_file"]].to_csv(
        out_dir / f"grouped_{n_folds}fold_{k}_queries.csv", index=False, encoding="utf-8")
    fit = train[~is_held].reset_index(drop=True)
    ref_db = train.loc[refs].reset_index(drop=True)
    print(f"[grouped fold {k}/{n_folds}] held products {len(held)}, training images {len(fit)}, "
          f"DB-only references {len(ref_db)}, selection queries {len(hold)}")
    return {**data, "train": fit, "extra_db": ref_db}, hold


def run_seed(cfg: dict, data: dict, seed: int, run_dir: Path) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    device = get_device(cfg)
    num_classes = len(data["class_names"])
    model, head = build_model(cfg, num_classes)
    model.to(device)
    if head is not None:
        head.to(device)
    fwd = nn.DataParallel(model) if device.type == "cuda" and torch.cuda.device_count() > 1 else model

    if cfg["selection"] in ("train_holdout", "grouped_kfold"):
        # selection and report both come from reference images; validation scenes are never read
        split = train_holdout_split if cfg["selection"] == "train_holdout" else grouped_kfold_split
        data, sel_q = split(data, cfg)
        rep_q = None
    evaluator = Evaluator(data, cfg, device)
    if cfg["selection"] not in ("train_holdout", "grouped_kfold"):  # these two never read validation scenes
        sel_q, rep_q = split_queries(evaluator.queries(), cfg)
    primary = cfg["retrieval"][0]
    # grouped_kfold: no per-fold epoch choice (the epoch is chosen across folds from history.csv)
    tracks_best = sel_q is not None and cfg["selection"] != "grouped_kfold"
    history, best = [], {"score": -1.0, "epoch": 0, "state": None, "head": None}
    init_from = load_init_checkpoint(model, head, cfg, seed) if cfg["init_checkpoint"] else None
    if init_from:
        print(f"[seed {seed}] initialised from {init_from}")

    if head is not None and cfg["epochs"] > 0:
        mean, std = model.backbone.mean, model.backbone.std
        if cfg["feature_cache"]:
            batches = _cached_train_batches(model, data, cfg, device, seed)
        else:
            batches = _image_train_batches(data, cfg, device, seed, mean, std)
        stale = 0
        opt, sched = _optimizer(model, head, cfg), None
        sched = _scheduler(opt, cfg)
        use_amp = cfg["amp"] and device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        log_set = sel_q if sel_q is not None else rep_q

        for epoch in range(1, cfg["epochs"] + 1):
            fwd.train()
            head.train()
            losses, t0 = [], time.time()
            bar = tqdm(batches(epoch), desc=f"seed {seed} epoch {epoch}/{cfg['epochs']}", leave=False)
            for inputs, labels in bar:
                labels = labels.to(device, torch.long)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    emb = model.embed_features(inputs) if cfg["feature_cache"] else fwd(inputs)
                with torch.autocast(device_type=device.type, enabled=False):
                    loss = head(emb.float(), labels)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                losses.append(loss.item())
                bar.set_postfix(loss=f"{np.mean(losses):.4f}")
            if sched is not None:
                sched.step()
            row = {"epoch": epoch, "loss": float(np.mean(losses)),
                   "lr_backbone": opt.param_groups[0]["lr"], "sec": round(time.time() - t0, 1)}

            if epoch % cfg["eval_every"] == 0 or epoch == cfg["epochs"]:
                res = evaluator.run(fwd, {"log": log_set}, [primary], seed)
                score = res[("log", primary)][0]["top1"]
                row[f"eval_top1_{primary}"] = score
                tag = "select" if sel_q is not None and cfg["selection"] == "holdout" else "valid"
                print(f"[seed {seed}] epoch {epoch}: loss {row['loss']:.4f}  {tag} top1 ({primary}) {score:.4f}")
                if tracks_best and score > best["score"]:
                    best = {"score": score, "epoch": epoch, "state": model_state(model),
                            "head": cpu_state(head)}
                    stale = 0
                else:
                    stale += 1
            history.append(row)
            pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
            if cfg["early_stop_patience"] and stale >= cfg["early_stop_patience"]:
                print(f"[seed {seed}] early stop at epoch {epoch} "
                      f"(best epoch {best['epoch']}, {primary} {best['score']:.4f})")
                break

        final_state = {"state": model_state(model), "head": cpu_state(head), "epoch": epoch}
        if tracks_best and best["state"] is not None:
            load_model_state(model, best["state"])
            head.load_state_dict(best["head"])
            chosen_epoch = best["epoch"]
        else:
            chosen_epoch = epoch
        if cfg["save_checkpoint"]:
            torch.save({"cfg": cfg, "class_names": data["class_names"], "epoch": chosen_epoch,
                        "model": model_state(model), "head": cpu_state(head),
                        "final": final_state}, run_dir / "checkpoint.pt")
    else:
        chosen_epoch = 0

    # ---- final report ----
    report_set = rep_q if rep_q is not None else sel_q  # train_holdout: report the selection set
    res = evaluator.run(fwd, {"report": report_set}, cfg["retrieval"], seed)
    out = {"seed": seed, "epoch": chosen_epoch, "selection": cfg["selection"], "init_from": init_from,
           "optimistic": cfg["selection"] == "valid_best", "methods": {}}
    for (_, method), (metrics, preds) in res.items():
        out["methods"][method] = metrics
        preds.to_csv(run_dir / f"predictions_{method}.csv", index=False, encoding="utf-8")
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    m = out["methods"][primary]
    print(f"[seed {seed}] report ({len(report_set)} queries, {primary}): top1 {m['top1']:.4f}  "
          f"top5 {m['top5']:.4f}  class-mean {m['class_mean_top1']:.4f}")
    return out


def run_seed_folds(cfg: dict, data: dict, seed: int, run_dir: Path) -> dict:
    """holdout_fold: both -> train twice (each scene half selects once, the other reports) and
    merge the two report halves, so every query is reported exactly once, never by a model
    selected on its own scene."""
    if cfg["holdout_fold"] != "both":
        return run_seed(cfg, data, seed, run_dir)
    outs, preds = [], {m: [] for m in cfg["retrieval"]}
    for fold in (0, 1):
        fcfg = {**cfg, "holdout_fold": fold}
        outs.append(run_seed(fcfg, data, seed, run_dir / f"fold{fold}"))
        for m in cfg["retrieval"]:
            preds[m].append(pd.read_csv(run_dir / f"fold{fold}" / f"predictions_{m}.csv", encoding="utf-8"))
    out = {"seed": seed, "epoch": [o["epoch"] for o in outs], "selection": "holdout_2fold",
           "init_from": outs[0]["init_from"], "optimistic": False, "methods": {}}
    for m in cfg["retrieval"]:
        df = pd.concat(preds[m], ignore_index=True)
        df.to_csv(run_dir / f"predictions_{m}.csv", index=False, encoding="utf-8")
        out["methods"][m] = metrics_from_predictions(df, cfg["size_bins"], cfg["shot_bins"])
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    m = out["methods"][cfg["retrieval"][0]]
    print(f"[seed {seed}] 2-fold report ({m['n_queries']} queries, {cfg['retrieval'][0]}): "
          f"top1 {m['top1']:.4f}  top5 {m['top5']:.4f}  class-mean {m['class_mean_top1']:.4f}")
    return out


def summarize(cfg: dict, per_seed: list[dict], run_root: Path) -> pd.DataFrame:
    rows = []
    for method in cfg["retrieval"]:
        flat = [flatten(r["methods"][method]) for r in per_seed]
        keys = [k for k, v in flat[0].items() if isinstance(v, (int, float)) or v is None]
        for k in keys:
            vals = np.array([f[k] for f in flat if f.get(k) is not None], dtype=float)
            rows.append({"method": method, "metric": k,
                         "mean": float(vals.mean()) if len(vals) else None,
                         "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                         "n_seeds": int(len(vals))})
    summary = pd.DataFrame(rows)
    summary.to_csv(run_root / "summary.csv", index=False)

    # one line per (run, method) in a shared table, for building the paper tables
    table = resolve_path(cfg["output_dir"]) / "results.csv"
    lines = []
    for method in cfg["retrieval"]:
        s = summary[summary["method"] == method].set_index("metric")
        lines.append({
            "run_name": cfg["run_name"], "backbone": cfg["backbone"], "loss": cfg["loss"],
            "embedding_dim": cfg["embedding_dim"], "trainable_blocks": cfg["trainable_blocks"],
            "pooling": cfg["pooling"], "adapter": cfg["adapter"], "resize_mode": cfg["resize_mode"],
            "epochs": cfg["epochs"], "train_augs": "+".join(cfg["train_augs"]),
            "db_augs": "+".join(cfg["db_augs"]),
            "db_scales": "+".join("full" if s is None else str(s) for s in cfg["db_scales"]),
            "eval_protocol": cfg["eval_protocol"],
            "selection": cfg["selection"] + ("_2fold" if cfg["selection"] == "holdout"
                                             and cfg["holdout_fold"] == "both" else ""),
            "region_pad": cfg["region_pad"], "center_features": cfg["center_features"],
            "method": method,
            "n_seeds": int(s.loc["top1", "n_seeds"]),
            **{f"{k}_mean": s.loc[k, "mean"] for k in ("top1", "top5", "class_mean_top1")},
            **{f"{k}_std": s.loc[k, "std"] for k in ("top1", "top5", "class_mean_top1")},
        })
    new = pd.DataFrame(lines)
    if table.exists():
        old = pd.read_csv(table)
        old = old[old["run_name"] != cfg["run_name"]]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(table, index=False)
    return summary


def save_config(cfg: dict, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
