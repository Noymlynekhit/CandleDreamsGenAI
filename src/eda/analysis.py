"""EDA for synthetic tampering datasets (the course's 8-point checklist).

    python -m src.eda.analysis --data data/samples/toy_generated --out visuals/result_figures/eda_toy

Each ``check_*`` function takes a loaded :class:`Dataset`, saves captioned PNG
figure(s) into ``out`` where useful, and returns a dict of small DataFrames /
scalars. ``run_all`` calls them all and writes ``summary.md`` (numbers plus a
TODO interpretation line per check -- the interpretation is for the students).
"""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from src.data.registry import assert_no_leakage  # noqa: E402

LEAK_AUC_FLAG = 0.6
NUISANCE = ["pp_jpeg_quality", "pp_rescale", "pp_gauss_sigma", "img_w", "img_h"]


# --------------------------------------------------------------------------- loading
@dataclass
class Dataset:
    """A generated dataset directory loaded into DataFrames."""

    root: Path
    df: pd.DataFrame
    rejects: pd.DataFrame
    registry: dict[str, str] = field(default_factory=dict)  # doc_id -> source image path (relative)
    source_root: Path | None = None

    @property
    def tampered(self) -> pd.DataFrame:
        return self.df[self.df["label"] == "tampered"]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _flatten(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Rows -> DataFrame with ``qc.*``, ``pp_*`` columns and ``roi_*`` / area helpers."""
    df = pd.json_normalize(rows, sep=".") if rows else pd.DataFrame()
    for col in ("sample_id", "doc_id", "group_id", "split", "label", "editor"):
        if col not in df:
            df[col] = pd.Series(dtype=object)
    for k in ("jpeg_quality", "rescale", "gauss_sigma"):
        src = f"postprocess.{k}"
        df[f"pp_{k}"] = pd.to_numeric(df[src], errors="coerce") if src in df else np.nan
    if "roi_bbox" in df:
        b = df["roi_bbox"].map(lambda v: v if isinstance(v, (list, tuple)) and len(v) == 4 else [np.nan] * 4)
        arr = np.array(b.tolist(), dtype=float).reshape(-1, 4)
        df["roi_area"] = (arr[:, 2] - arr[:, 0]) * (arr[:, 3] - arr[:, 1])
    return df


def load_dataset(data: str | Path, source_root: str | Path | None = None,
                 registry: str | Path | None = None) -> Dataset:
    """Load metadata/rejects; locate the registry via args or ``run_info.json``."""
    root = Path(data)
    cfg = {}
    if (root / "run_info.json").exists():
        cfg = json.loads((root / "run_info.json").read_text()).get("config", {})
    reg_path = Path(registry) if registry else (Path(cfg["registry"]) if cfg.get("registry") else None)
    src = Path(source_root) if source_root else (Path(cfg["source_root"]) if cfg.get("source_root") else None)
    reg = {r["doc_id"]: r["image_path"] for r in _read_jsonl(reg_path)} if reg_path else {}
    ds = Dataset(root, _flatten(_read_jsonl(root / "metadata.jsonl")),
                 _flatten(_read_jsonl(root / "rejects.jsonl")), reg, src)
    _add_image_sizes(ds)
    return ds


def _add_image_sizes(ds: Dataset) -> None:
    """Read width/height from image headers (missing files -> NaN)."""
    sizes = []
    for p in ds.df.get("image_path", pd.Series(dtype=object)):
        try:
            with Image.open(ds.root / p) as im:
                sizes.append(im.size)
        except (OSError, TypeError):
            sizes.append((np.nan, np.nan))
    ds.df["img_w"] = [s[0] for s in sizes]
    ds.df["img_h"] = [s[1] for s in sizes]


# --------------------------------------------------------------------------- helpers
def _save(fig: plt.Figure, out: Path, name: str, caption: str) -> str:
    """Add a caption under the figure, save as PNG, return the file name."""
    fig.text(0.5, 0.005, caption, ha="center", va="bottom", fontsize=8, style="italic", wrap=True)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name, dpi=130)
    plt.close(fig)
    return name


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    return df[name] if name in df else pd.Series(np.nan, index=df.index)


def _stacked_bar(ax: plt.Axes, table: pd.DataFrame, title: str, xlabel: str) -> None:
    if table.empty:
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
    else:
        table.plot(kind="bar", stacked=True, ax=ax, rot=30)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("samples")


def _gray_crop(img: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    return img[y0:y1, x0:x1].astype(np.float32).mean(axis=2)


def _load_rgb(path: Path) -> np.ndarray | None:
    try:
        return np.asarray(Image.open(path).convert("RGB"))
    except (OSError, ValueError):
        return None


def _mask(path: Path) -> np.ndarray | None:
    arr = _load_rgb(path)
    return None if arr is None else arr[..., 0] > 127


# --------------------------------------------------------------------------- 1 sanity
def check_sanity(ds: Dataset, out: Path) -> dict[str, Any]:
    """Counts, missing files, duplicate ids, empty masks, image-size distribution."""
    df, t = ds.df, ds.tampered
    counts = df.groupby(["split", "label", "editor"]).size().rename("n").reset_index()

    def missing(col: str) -> list[str]:
        vals = [v for v in _col(df, col) if isinstance(v, str)]
        return [v for v in vals if not (ds.root / v).exists()]

    empty = []
    for _, r in t.iterrows():
        m = _mask(ds.root / r["mask_path"]) if isinstance(r.get("mask_path"), str) else None
        if m is not None and not m.any():
            empty.append(r["sample_id"])
    auth_with_mask = int(df[(df["label"] == "authentic")]["mask_path"].notna().sum()) if "mask_path" in df else 0
    res = {
        "counts": counts,
        "n_samples": len(df), "n_rejects": len(ds.rejects),
        "missing_images": missing("image_path"), "missing_masks": missing("mask_path"),
        "missing_diff_masks": missing("diff_mask_path"),
        "duplicate_sample_ids": df["sample_id"][df["sample_id"].duplicated()].tolist(),
        "empty_masks_tampered": empty, "authentic_with_mask": auth_with_mask,
    }
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    piv = counts.assign(cls=counts["label"] + "/" + counts["editor"]).pivot_table(
        index="split", columns="cls", values="n", fill_value=0)
    _stacked_bar(axes[0], piv, "Samples per split, label and editor", "split")
    axes[1].hist(df["img_w"].dropna(), bins=15, color="C0")
    axes[1].set(title="Image width distribution", xlabel="width (px)", ylabel="images")
    axes[2].hist(df["img_h"].dropna(), bins=15, color="C1")
    axes[2].set(title="Image height distribution", xlabel="height (px)", ylabel="images")
    res["figure"] = _save(fig, out, "01_sanity.png",
                          "Fig 1. Dataset composition and image size distribution (post-processed pages).")
    res["size_summary"] = df[["img_w", "img_h"]].describe().loc[["min", "mean", "max"]].round(1)
    return res


# --------------------------------------------------------------------------- 2 coverage
def check_coverage(ds: Dataset, out: Path) -> dict[str, Any]:
    """Role x size_bin x editor cross-tab and field_category counts."""
    t = ds.tampered.copy()
    for c in ("qc.role", "qc.size_bin", "field_category"):
        if c not in t:
            t[c] = "n/a"
    cross = t.groupby(["qc.role", "qc.size_bin", "editor"]).size().rename("n").reset_index()
    cats = t["field_category"].fillna("n/a").value_counts().rename_axis("field_category").reset_index(name="n")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    piv = cross.assign(cell=cross["qc.size_bin"] + "/" + cross["editor"]).pivot_table(
        index="qc.role", columns="cell", values="n", fill_value=0)
    if not piv.empty:
        _stacked_bar(axes[0], piv, "Tampered samples: role x size bin / editor", "field role")
    axes[1].barh(cats["field_category"], cats["n"], color="C2")
    axes[1].set(title="Field categories", xlabel="samples", ylabel="CORD category")
    name = _save(fig, out, "02_coverage.png", "Fig 2. Coverage of field roles, ROI size bins, editors and categories.")
    return {"cross_tab": cross, "field_categories": cats, "figure": name}


# --------------------------------------------------------------------------- 3 realism
def _ref_box(roi: tuple[int, int, int, int], shape: tuple[int, ...], rng: random.Random) -> tuple[int, int, int, int] | None:
    """A same-size box elsewhere on the page that does not overlap ``roi``."""
    x0, y0, x1, y1 = roi
    w, h = x1 - x0, y1 - y0
    H, W = shape[:2]
    if w >= W or h >= H:
        return None
    for _ in range(50):
        rx, ry = rng.randint(0, W - w), rng.randint(0, H - h)
        if rx + w <= x0 or rx >= x1 or ry + h <= y0 or ry >= y1:
            return rx, ry, rx + w, ry + h
    return None


def realism_stats(ds: Dataset, seed: int = 0) -> pd.DataFrame:
    """Per tampered sample: gray mean/std inside ROI vs a same-size region elsewhere."""
    rng, rows = random.Random(seed), []
    for _, r in ds.tampered.iterrows():
        img = _load_rgb(ds.root / r["image_path"])
        if img is None or not isinstance(r.get("roi_bbox"), list):
            continue
        roi = tuple(int(v) for v in r["roi_bbox"])
        ref = _ref_box(roi, img.shape, rng)
        if ref is None:
            continue
        a, b = _gray_crop(img, roi), _gray_crop(img, ref)
        rows.append({"sample_id": r["sample_id"], "editor": r["editor"], "roi_mean": a.mean(), "roi_std": a.std(),
                     "ref_mean": b.mean(), "ref_std": b.std()})
    return pd.DataFrame(rows)


def _source_path(ds: Dataset, doc_id: str) -> Path | None:
    rel = ds.registry.get(doc_id)
    return (ds.source_root / rel) if (rel and ds.source_root) else None


def crop_grid(ds: Dataset, out: Path, n: int = 8, seed: int = 0, pad: int = 6) -> str | None:
    """Figure of N random tampered ROI crops: source (top) vs edited (bottom)."""
    t = ds.tampered
    if t.empty:
        return None
    pick = t.sample(n=min(n, len(t)), random_state=seed)
    fig, axes = plt.subplots(2, len(pick), figsize=(2.6 * len(pick), 2.6), squeeze=False)
    for j, (_, r) in enumerate(pick.iterrows()):
        x0, y0, x1, y1 = (int(v) for v in r["roi_bbox"])
        edited, sp = _load_rgb(ds.root / r["image_path"]), _source_path(ds, r["doc_id"])
        source = _load_rgb(sp) if sp else None
        for i, (img, lab) in enumerate(((source, "source"), (edited, "edited"))):
            ax = axes[i, j]
            ax.axis("off")
            if img is None:
                ax.text(0.5, 0.5, "n/a", ha="center", va="center")
                continue
            H, W = img.shape[:2]
            ax.imshow(img[max(0, y0 - pad):min(H, y1 + pad), max(0, x0 - pad):min(W, x1 + pad)])
            ax.set_title(f"{lab}: {r['editor']}" if i else lab, fontsize=7)
    return _save(fig, out, "03_roi_crops.png",
                 "Fig 3b. Random tampered ROI crops, source (top, un-post-processed) vs edited (bottom, post-processed).")


def check_realism(ds: Dataset, out: Path, n_crops: int = 8) -> dict[str, Any]:
    """ROI-vs-elsewhere intensity statistics per editor plus a crop grid."""
    st = realism_stats(ds)
    per = pd.DataFrame()
    if not st.empty:
        per = st.groupby("editor")[["roi_mean", "ref_mean", "roi_std", "ref_std"]].agg(["mean", "std"]).round(2)
        per.columns = ["_".join(c) for c in per.columns]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        x = np.arange(len(per))
        for ax, key, lab in ((axes[0], "mean", "mean gray level"), (axes[1], "std", "std of gray level")):
            ax.bar(x - 0.2, per[f"roi_{key}_mean"], 0.4, label="ROI")
            ax.bar(x + 0.2, per[f"ref_{key}_mean"], 0.4, label="same-size region elsewhere")
            ax.set_xticks(x, per.index)
            ax.set(title=f"ROI vs elsewhere: {lab}", xlabel="editor", ylabel=lab)
            ax.legend(fontsize=7)
        _save(fig, out, "03_realism_stats.png", "Fig 3a. Cheap realism proxy: intensity statistics inside vs outside the edited ROI.")
    return {"per_editor": per, "crop_figure": crop_grid(ds, out, n_crops), "per_sample": st}


# --------------------------------------------------------------------------- 4 variability
def check_variability(ds: Dataset, out: Path, max_hamming: int = 6) -> dict[str, Any]:
    """Near-duplicate pHash pairs inside each split, unique target texts, ROI areas."""
    import imagehash

    rows = []
    for split, g in ds.df.groupby("split"):
        hs = []
        for p, d in zip(g["image_path"], g["doc_id"]):
            try:
                hs.append((d, imagehash.phash(Image.open(ds.root / p))))
            except (OSError, TypeError):
                continue
        # pairs from the same source doc (authentic vs its edits) are near-identical by design: skip them
        pairs = sum(1 for i in range(len(hs)) for j in range(i + 1, len(hs))
                    if hs[i][0] != hs[j][0] and hs[i][1] - hs[j][1] <= max_hamming)
        rows.append({"split": split, "n_images": len(hs), "near_dup_pairs": pairs})
    t = ds.tampered
    tt = t["target_text"].dropna() if "target_text" in t else pd.Series(dtype=object)
    res = {"near_duplicates": pd.DataFrame(rows), "max_hamming": max_hamming,
           "n_target_texts": len(tt), "n_unique_target_texts": int(tt.nunique())}
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(_col(t, "roi_area").dropna(), bins=15, color="C3")
    ax.set(title="ROI area distribution (tampered)", xlabel="ROI area (px^2)", ylabel="samples")
    res["figure"] = _save(fig, out, "04_roi_area.png", "Fig 4. Area of the edited region (semantic mask / ROI box).")
    return res


# --------------------------------------------------------------------------- 5 label quality
def label_quality(ds: Dataset) -> pd.DataFrame:
    """Per tampered sample: IoU(semantic, diff mask) and fraction of mask pixels changed."""
    rows = []
    for _, r in ds.tampered.iterrows():
        if not (isinstance(r.get("mask_path"), str) and isinstance(r.get("diff_mask_path"), str)):
            continue
        sem, dif = _mask(ds.root / r["mask_path"]), _mask(ds.root / r["diff_mask_path"])
        if sem is None or dif is None or sem.shape != dif.shape:
            continue
        inter, union = (sem & dif).sum(), (sem | dif).sum()
        rows.append({"sample_id": r["sample_id"], "editor": r["editor"],
                     "iou": inter / union if union else np.nan,
                     "changed_frac": inter / sem.sum() if sem.any() else np.nan})
    return pd.DataFrame(rows)


def _per_editor_hists(ax: plt.Axes, df: pd.DataFrame, col: str, title: str, xlabel: str, bins: int = 15) -> None:
    for ed, g in df.groupby("editor"):
        ax.hist(g[col].dropna(), bins=bins, alpha=0.6, label=ed)
    ax.set(title=title, xlabel=xlabel, ylabel="samples")
    ax.legend(fontsize=7)


def check_label_quality(ds: Dataset, out: Path) -> dict[str, Any]:
    """Semantic vs diff mask agreement and QC reject reasons."""
    lq = label_quality(ds)
    reasons = pd.Series(dtype=int)
    if not ds.rejects.empty and "qc.reasons" in ds.rejects:
        reasons = ds.rejects["qc.reasons"].explode().dropna().value_counts()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    if not lq.empty:
        _per_editor_hists(axes[0], lq, "iou", "IoU: semantic vs diff mask", "IoU")
        _per_editor_hists(axes[1], lq, "changed_frac", "Fraction of semantic mask actually changed", "changed fraction")
    if reasons.empty:
        axes[2].text(0.5, 0.5, "no rejects", ha="center", va="center", transform=axes[2].transAxes)
    else:
        reasons.plot(kind="bar", ax=axes[2], rot=30, color="C3")
    axes[2].set(title=f"QC reject reasons (n={len(ds.rejects)})", xlabel="reason", ylabel="rejected samples")
    name = _save(fig, out, "05_label_quality.png", "Fig 5. Label quality: mask agreement per editor, and why samples failed QC.")
    summ = lq.groupby("editor")[["iou", "changed_frac"]].agg(["mean", "min"]).round(3) if not lq.empty else lq
    if not lq.empty:
        summ.columns = ["_".join(c) for c in summ.columns]
    return {"per_editor": summ, "reject_reasons": reasons.rename_axis("reason").reset_index(name="n"), "figure": name}


# --------------------------------------------------------------------------- 6 leakage
def shortcut_auc(df: pd.DataFrame, seed: int = 0, n_splits: int = 5) -> dict[str, Any]:
    """Grouped-CV ROC AUC of a shallow tree predicting label from nuisance metadata."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.tree import DecisionTreeClassifier

    X = df[NUISANCE].copy()
    X["pp_jpeg_quality"] = X["pp_jpeg_quality"].fillna(0)  # no JPEG -> 0
    X = X.fillna(-1).to_numpy()
    y = (df["label"] == "tampered").astype(int).to_numpy()
    groups = df["group_id"].to_numpy()
    k = min(n_splits, len(set(groups)))
    if k < 2 or len(set(y)) < 2:
        return {"auc": float("nan"), "note": "too few groups/classes"}
    oof = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        if len(set(y[tr])) < 2:
            continue
        clf = DecisionTreeClassifier(max_depth=3, min_samples_leaf=3, random_state=seed).fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    ok = ~np.isnan(oof)
    if ok.sum() == 0 or len(set(y[ok])) < 2:
        return {"auc": float("nan"), "note": "no valid folds"}
    auc = float(roc_auc_score(y[ok], oof[ok]))
    return {"auc": auc, "flag": auc > LEAK_AUC_FLAG, "n_folds": k}


def check_leakage(ds: Dataset, out: Path) -> dict[str, Any]:
    """No doc/group across splits; nuisance-variable label predictability."""
    try:
        assert_no_leakage(ds.df.to_dict("records"))
        leak = "OK: no doc_id or group_id spans more than one split"
    except AssertionError as e:
        leak = f"FAIL: {e}"
    sc = shortcut_auc(ds.df)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col, lab in zip(axes, ["pp_jpeg_quality", "pp_rescale", "pp_gauss_sigma"],
                            ["JPEG quality (NaN = none)", "rescale factor", "gaussian sigma"]):
        for label, g in ds.df.groupby("label"):
            ax.hist(g[col].dropna(), bins=10, alpha=0.6, label=label)
        ax.set(title=f"{lab} by label", xlabel=lab, ylabel="samples")
        ax.legend(fontsize=7)
    name = _save(fig, out, "06_shortcuts.png",
                 f"Fig 6. Post-processing nuisance variables by label (grouped-CV tree AUC = {sc['auc']:.3f}).")
    return {"leakage": leak, "shortcut": sc, "figure": name}


# --------------------------------------------------------------------------- 7 balance
def check_balance(ds: Dataset, out: Path) -> dict[str, Any]:
    """Label, role and editor balance per split."""
    df = ds.df.copy()
    df["qc.role"] = _col(df, "qc.role").fillna("(authentic)")
    label = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    role = df[df["label"] == "tampered"].groupby(["split", "qc.role"]).size().unstack(fill_value=0)
    editor = df[df["label"] == "tampered"].groupby(["split", "editor"]).size().unstack(fill_value=0)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, tab, ttl in zip(axes, (label, role, editor), ("Label", "Field role (tampered)", "Editor (tampered)")):
        if not tab.empty:
            _stacked_bar(ax, tab, f"{ttl} balance per split", "split")
    name = _save(fig, out, "07_balance.png", "Fig 7. Label, role and editor balance per split.")
    return {"label": label, "role": role, "editor": editor, "figure": name}


# --------------------------------------------------------------------------- 8 difficulty
def check_difficulty(ds: Dataset, out: Path, k: int = 10) -> dict[str, Any]:
    """Distribution of edit strength per editor; the k most subtle samples."""
    t = ds.tampered.copy()
    for c in ("qc.roi_mean_abs_diff", "qc.roi_changed_frac"):
        if c not in t:
            t[c] = np.nan
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    _per_editor_hists(axes[0], t, "qc.roi_mean_abs_diff", "ROI mean |delta| (low = subtle)", "mean abs diff (gray levels)")
    _per_editor_hists(axes[1], t, "qc.roi_changed_frac", "ROI changed fraction (low = subtle)", "changed fraction")
    name = _save(fig, out, "08_difficulty.png", "Fig 8. Edit strength per editor; low values mean subtle, hard-to-detect edits.")
    cols = ["sample_id", "editor", "qc.roi_mean_abs_diff", "qc.roi_changed_frac", "original_text", "target_text"]
    cols = [c for c in cols if c in t]
    subtle = t.sort_values("qc.roi_mean_abs_diff")[cols].head(k).reset_index(drop=True)
    stats = t.groupby("editor")[["qc.roi_mean_abs_diff", "qc.roi_changed_frac"]].agg(["count", "mean", "std", "min", "median", "max"]).round(3) if not t.empty else t
    if not t.empty:
        stats.columns = ["_".join(c).replace("qc.roi_", "") for c in stats.columns]
    return {"per_editor": stats, "most_subtle": subtle, "figure": name}


# --------------------------------------------------------------------------- summary
def _md(obj: Any) -> str:
    if isinstance(obj, pd.DataFrame):
        if obj.empty:
            return "_(empty)_"
        keep = not isinstance(obj.index, pd.RangeIndex)
        obj = obj.reset_index() if keep else obj
        return obj.to_markdown(index=False) if _has_tabulate() else "```\n" + obj.to_string(index=False) + "\n```"
    if isinstance(obj, pd.Series):
        return _md(obj.to_frame())
    return str(obj)


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def _section(title: str, body: list[str], figs: list[str | None]) -> str:
    imgs = "\n".join(f"![{f}]({f})" for f in figs if f)
    todo = "**Interpretation:** TODO (students: one sentence - what does this tell us, and what would we change?)"
    return f"## {title}\n\n" + "\n\n".join(body) + f"\n\n{imgs}\n\n{todo}\n"


def write_summary(res: dict[str, dict[str, Any]], ds: Dataset, out: Path) -> Path:
    """Render ``summary.md`` from the check results (numbers only; interpretations are TODO)."""
    s, c, r, v = res["sanity"], res["coverage"], res["realism"], res["variability"]
    q, lk, b, d = res["label_quality"], res["leakage"], res["balance"], res["difficulty"]
    parts = [f"# EDA summary: `{ds.root}`\n", f"Samples: {s['n_samples']} | rejects: {s['n_rejects']}\n"]
    parts.append(_section("1. Sanity", [
        _md(s["counts"]),
        f"- missing images: {len(s['missing_images'])}; masks: {len(s['missing_masks'])}; diff masks: {len(s['missing_diff_masks'])}",
        f"- duplicate sample_ids: {len(s['duplicate_sample_ids'])}",
        f"- tampered samples with empty mask: {len(s['empty_masks_tampered'])}; authentic samples with a mask: {s['authentic_with_mask']}",
        "Image size (px):\n\n" + _md(s["size_summary"])], [s["figure"]]))
    parts.append(_section("2. Coverage", ["Role x size bin x editor:\n\n" + _md(c["cross_tab"]),
                                           "Field categories:\n\n" + _md(c["field_categories"])], [c["figure"]]))
    parts.append(_section("3. Realism", ["ROI vs same-size region elsewhere (per editor; mean/std over samples):\n\n" + _md(r["per_editor"])],
                          ["03_realism_stats.png" if not r["per_editor"].empty else None, r["crop_figure"]]))
    parts.append(_section("4. Variability", [
        f"Near-duplicate pHash pairs between different source docs (Hamming <= {v['max_hamming']}) within each split:\n\n" + _md(v["near_duplicates"]),
        f"- unique target_text: {v['n_unique_target_texts']} of {v['n_target_texts']} tampered samples"], [v["figure"]]))
    parts.append(_section("5. Label quality", ["Semantic vs diff mask:\n\n" + _md(q["per_editor"]),
                                               "QC reject reasons:\n\n" + _md(q["reject_reasons"])], [q["figure"]]))
    sc = lk["shortcut"]
    flag = "FLAG (> %.1f)" % LEAK_AUC_FLAG if sc.get("flag") else "ok"
    parts.append(_section("6. Leakage / shortcuts", [
        f"- split leakage: {lk['leakage']}",
        f"- nuisance-only decision tree, grouped CV by group_id: ROC AUC = {sc['auc']:.3f} ({flag}; ~0.5 expected)"
        + (f" - {sc['note']}" if "note" in sc else "")], [lk["figure"]]))
    parts.append(_section("7. Bias & balance", ["Label per split:\n\n" + _md(b["label"]), "Role per split (tampered):\n\n" + _md(b["role"]),
                                                "Editor per split (tampered):\n\n" + _md(b["editor"])], [b["figure"]]))
    parts.append(_section("8. Difficulty", ["Edit-strength statistics per editor:\n\n" + _md(d["per_editor"]),
                                            "10 most subtle tampered samples:\n\n" + _md(d["most_subtle"])], [d["figure"]]))
    path = out / "summary.md"
    path.write_text("\n".join(parts))
    return path


def run_all(data: str | Path, out: str | Path, source_root: str | Path | None = None,
            registry: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Run all eight checks, save figures and ``summary.md`` into ``out``."""
    ds, outp = load_dataset(data, source_root, registry), Path(out)
    outp.mkdir(parents=True, exist_ok=True)
    res = {"sanity": check_sanity(ds, outp), "coverage": check_coverage(ds, outp), "realism": check_realism(ds, outp),
           "variability": check_variability(ds, outp), "label_quality": check_label_quality(ds, outp),
           "leakage": check_leakage(ds, outp), "balance": check_balance(ds, outp), "difficulty": check_difficulty(ds, outp)}
    write_summary(res, ds, outp)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True, help="dataset dir written by src.generation.run")
    ap.add_argument("--out", required=True, help="output dir for figures + summary.md")
    ap.add_argument("--source-root", default=None, help="root of source images (default: run_info.json config)")
    ap.add_argument("--registry", default=None, help="registry.jsonl (default: run_info.json config)")
    a = ap.parse_args()
    run_all(a.data, a.out, a.source_root, a.registry)
    print(f"wrote figures and summary.md to {a.out}")


if __name__ == "__main__":
    main()
