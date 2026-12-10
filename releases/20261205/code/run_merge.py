"""A(数据集_统一/A) + B(数据集_统一/B) 合并训练：留一佩戴块。

- 默认单种子（train.seed=42），产物 `fold_<block>`；
- `--seeds 42,43,44`：每个种子各训一遍，产物 `fold_<block>_s<seed>`，
  汇总给 per-fold 均值±标准差（单种子五折的方差足以淹没 2~4 点的真实差异）。
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parent
PY = sys.executable
DATA = PROJ / "数据集_统一"
A_ROOT = DATA / "A_20261123_P01wear01"
B_ROOT = DATA / "B_20261124_P01wear02-06"
D2_ROOT = PROJ / "数据集_02" / "recordings_onset_v1"
BLOCKS = ["P01_wear02", "P01_wear03", "P01_wear04", "P01_wear05", "P01_wear06"]


def meta_of(p: Path) -> dict:
    return json.loads((p / "metadata.json").read_text(encoding="utf-8"))


def build_merged(tag: str, include_d2: bool = False) -> Path:
    d = PROJ / "runs" / "_merged" / tag
    if d.exists():
        shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    ex = _excluded()
    roots = [(A_ROOT, None), (B_ROOT, None)]
    if include_d2:
        roots.append((D2_ROOT, "dev"))
    for root, split in roots:
        if split is None:
            items = [p for p in sorted(root.iterdir()) if p.is_dir() and p.name not in ex]
        else:
            items = d2_sessions(split)
        for p in items:
            link = d / p.name
            if link.exists():
                raise SystemExit(f"session 名冲突：{p.name}")
            r = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(p)],
                               text=True, capture_output=True)
            if r.returncode != 0:
                raise SystemExit(f"junction 失败 {p.name}: {r.stdout}{r.stderr}")
    return d


def _d2_blocks() -> dict:
    f = D2_ROOT / "blocks.json"
    if not f.exists():
        return {}
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def d2_sessions(split: str | None = None) -> list[Path]:
    blocks = _d2_blocks()
    out = []
    if not blocks:
        return out
    for p in sorted(D2_ROOT.iterdir()):
        if not p.is_dir() or p.name not in blocks:
            continue
        if split is not None and blocks[p.name].get("split") != split:
            continue
        out.append(p)
    return out


def _excluded() -> set[str]:
    ex = PROJ / "数据集_统一" / "EXCLUDED.json"
    if not ex.exists():
        return set()
    try:
        return set(json.loads(ex.read_text(encoding="utf-8")).get("sessions", []))
    except (OSError, ValueError):
        return set()


def sessions_of(root: Path, block: str | None = None) -> list[Path]:
    ex = _excluded()
    out = []
    for p in sorted(root.iterdir()):
        if not p.is_dir() or p.name in ex:
            continue
        if block is None or meta_of(p).get("subject_wear") == block:
            out.append(p)
    return out


def freeze_run(out: Path, config_path: str) -> None:
    """把当前源码与配置快照到 out/code/，写 sha256 清单——保证结果可复现。"""
    import hashlib
    import shutil
    code_dir = out / "code"
    code_dir.mkdir(parents=True, exist_ok=True)
    files = ["common.py", "dataset.py", "guided.py", "train.py", "evaluate.py",
             "infer_realtime.py", "run_merge.py", config_path]
    manifest = {}
    for name in files:
        src = PROJ / name
        if not src.exists():
            continue
        dst = code_dir / Path(name).name
        shutil.copy2(src, dst)
        manifest[Path(name).name] = hashlib.sha256(dst.read_bytes()).hexdigest()
    (out / "code_manifest.json").write_text(
        json.dumps({"frozen_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
                    "sha256": manifest}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[freeze] {len(manifest)} 个文件已快照到 {code_dir}", flush=True)


def run(args: list[str]) -> None:
    last = None
    for attempt in (1, 2):
        p = subprocess.run([PY, *args], cwd=PROJ, text=True, capture_output=True,
                           encoding="utf-8", errors="replace")
        if p.returncode == 0:
            return
        last = p
        print(f"[retry {attempt}] 失败：{args[0]}，{2 if attempt == 1 else 0} 秒后重试", flush=True)
        import time as _t
        _t.sleep(5)
    print(last.stdout[-1200:]); print(last.stderr[-2500:])
    raise SystemExit("失败：" + " ".join(args))


def agg(rep: dict, names: list[str]) -> dict:
    hit = tot = fp = 0
    hours = 0.0
    per = {}
    for s in names:
        r = rep.get(s)
        if not r:
            continue
        for c, v in r["per_class"].items():
            per.setdefault(c, [0, 0])
            per[c][0] += v["hit"]; per[c][1] += v["events"]
            hit += v["hit"]; tot += v["events"]
        fp += r["false_triggers"]
        hours += r["duration_s"] / 3600
    return {"hit": hit, "total": tot, "recall": hit / max(tot, 1),
            "fp_per_hour": fp / max(hours, 1e-6),
            "per_class": {c: f"{h}/{n}" for c, (h, n) in per.items()}}


def seed_config(base: str | None, seed: int, out: Path) -> Path:
    src = PROJ / (base or "config.json")
    cfg = json.loads(src.read_text(encoding="utf-8"))
    cfg["train"]["seed"] = seed
    p = out / f"config_seed{seed}.json"
    p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", default=None)
    ap.add_argument("--seeds", default=None, help="如 42,43,44；缺省用配置里的种子")
    ap.add_argument("--d2", action="store_true", help="把第二批 dev 轮（20 session）加入训练")
    ap.add_argument("--hold", default=None, help="逗号分隔的留出块，如 P01_wear02,P01_wear03")
    a = ap.parse_args()
    out = PROJ / a.out
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else [None]

    merged = build_merged(out.name, include_d2=bool(a.d2))
    freeze_run(out, a.config)
    a_sessions = [p.name for p in sessions_of(A_ROOT)]
    d2_names = [p.name for p in d2_sessions("dev")] if a.d2 else []
    print(f"A: {len(a_sessions)} session；B: {len(sessions_of(B_ROOT))} session；"
          f"D2 dev: {len(d2_names)} session；种子 {seeds}", flush=True)

    rows = []
    folds = a.folds.split(",") if a.folds else BLOCKS
    if a.hold:
        folds = ["hold"]
    for held in folds:
        hold_blocks = (a.hold.split(",") if a.hold else [held])
        b_train_blocks = [b for b in BLOCKS if b not in hold_blocks]
        # val 必须是【引导】session（含动作样本）；手动块只有 rest/arm_move，early stopping 看不到动作。
        def first_guided(block: str) -> str | None:
            for p in sessions_of(B_ROOT, block):
                head = (p / "events.csv").read_text(encoding="utf-8", errors="replace")[:3000]
                if "guide_session_start" in head:
                    return p.name
            return None

        val = [v for v in (first_guided(b) for b in b_train_blocks[:2]) if v]
        if len(val) < 2:
            raise SystemExit(f"折 {held} 找不到足够的引导 session 作为 val")
        train = a_sessions + d2_names + [p.name for b in b_train_blocks
                              for p in sessions_of(B_ROOT, b) if p.name not in val]
        test = [p.name for b in hold_blocks for p in sessions_of(B_ROOT, b)]
        splits = {s: "train" for s in train}
        splits.update({s: "val" for s in val})
        splits.update({s: "test" for s in test})
        sp = out / f"splits_{held}.json"
        sp.write_text(json.dumps(splits, ensure_ascii=False, indent=1), encoding="utf-8")

        for seed in seeds:
            suffix = "" if seed is None else f"_s{seed}"
            tag = f"fold_{held}{suffix}"
            evpath = out / f"eval_{held}{suffix}.json"
            cfg_path = out / "config_used.json" if seed is None else seed_config(a.config, seed, out)
            if seed is None:
                shutil.copy(PROJ / a.config, cfg_path)
            fold = out / tag
            if (fold / "model.npz").exists() and evpath.exists():
                print(f"[{held}/s{seed}] 已存在，跳过", flush=True)
            else:
                if fold.exists():
                    shutil.rmtree(fold)
                print(f"[{held}/s{seed}] 训练（{len(train)} train）…", flush=True)
                run(["train.py", "--data", str(merged), "--out", str(fold), "--splits", str(sp),
                     "--allow-mixed-subjects", "--no-onnx", "--config", str(cfg_path)])
                print(f"[{held}/s{seed}] 评估…", flush=True)
                run(["evaluate.py", "--model", str(fold / "model.npz"), "--data", str(merged),
                     "--out", str(evpath), "--config", str(cfg_path)])
            rows.append({"held": held, "seed": seed,
                         **agg(json.loads(evpath.read_text(encoding="utf-8")), test)})

    print(f"\n{'留出块':14s} {'种子':>5s} {'召回':>12s} {'误触发/h':>9s}")
    for r in rows:
        print(f"{r['held']:14s} {str(r['seed']):>5s} {r['hit']:3d}/{r['total']:<3d}={r['recall']:.3f} "
              f"{r['fp_per_hour']:9.0f}")

    print()
    for held in folds:
        rec = [r["recall"] for r in rows if r["held"] == held]
        fpv = [r["fp_per_hour"] for r in rows if r["held"] == held]
        if len(rec) > 1:
            print(f"{held}: 召回 {sum(rec)/len(rec):.3f} ± { (max(rec)-min(rec))/2:.3f}（n={len(rec)}）  "
                  f"误触 {sum(fpv)/len(fpv):.0f}/h")
    allrec = [r["recall"] for r in rows]
    if allrec:
        print(f"\n总均值：召回 {sum(allrec)/len(allrec):.3f}  极差 {max(allrec)-min(allrec):.3f}  n={len(allrec)}")
    (out / "merge_summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
