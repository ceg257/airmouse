"""train.py — 用采集工具的录制目录直接训练 MLP，并导出可部署的 ONNX

    python train.py --data <recordings 根目录> --out runs/v1
    python train.py --data ... --out runs/v1 --splits splits.json   # 复现固定划分

不依赖 torch：一个 36→32→16→K 的 MLP，numpy 手写前向/反向就够，合作者装好 numpy
就能训练。产物：
    model.npz    权重 + 归一化参数 + 类别表
    model.onnx   输入 (1,100,9) 原始窗口 → logits（上了板就能跑）
    report.json  窗口级指标、混淆矩阵、每个 session 的样本数、实际使用的划分
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np

from common import Model, check_preprocessing, features, features_batch, load_config, softmax
from dataset import assign_splits, discover, session_windows, subject_of

# ----------------------------------------------------------------------------- 数据装配
def build_split(cfg: dict, sessions: list[Path], splits: dict[str, str], split: str):
    rng = np.random.default_rng(cfg["train"]["seed"])
    X, names = [], []
    per_session = {}
    for s in sessions:
        if splits[s.name] != split:
            continue
        W, y, st = session_windows(s, cfg, rng)
        per_session[s.name] = st["per_class"]
        if not len(W):
            print(f"  ⚠ {s.name}: 没有可用窗口（检查 events.csv 与标签名）")
            continue
        ynames = np.array(st["classes"], dtype=object)[y]
        X.append(features_batch(W, cfg["features"]["bins"], cfg["features"].get("bands"),
                            bool(cfg["features"].get("corr", False)), cfg["device"]["emg_hz"]))
        names.append(ynames)
    if not X:
        raise SystemExit(f"{split} 集没有任何窗口")
    X, names = np.concatenate(X), np.concatenate(names)
    if split == "train" and cfg["train"].get("balance_classes", False):
        # 动作类窗数严重不均衡（hold 类标签长，窗数是 tap 类的 5 倍），按最少类对齐
        actions = [c for c in cfg["classes"] if c not in ("rest", "other")]
        counts = {c: int((names == c).sum()) for c in actions if (names == c).any()}
        if counts:
            cap = max(1, int(cfg["train"].get("balance_ratio", 1.0) * min(counts.values())))
            rng_b = np.random.default_rng(cfg["train"]["seed"] + 7)
            keep = np.ones(len(names), dtype=bool)
            for c in actions:
                idx = np.flatnonzero(names == c)
                if len(idx) > cap:
                    keep[idx] = False
                    keep[rng_b.choice(idx, size=cap, replace=False)] = True
            if not keep.all():
                print(f"  类别均衡：动作窗 {int((~np.isin(names, ['rest', 'other'])).sum())} → "
                      f"{int(keep.sum() - (np.isin(names, ['rest', 'other']) & keep).sum())}（每类 ≤{cap}）")
                X, names = X[keep], names[keep]
    return X, names, per_session


def encode(names: np.ndarray, classes: list[str]) -> np.ndarray:
    idx = {c: i for i, c in enumerate(classes)}
    missing = sorted(set(names) - set(idx))
    if missing:
        raise SystemExit(f"训练集出现未配置的类别 {missing}，请检查 config.classes / label_to_class")
    return np.array([idx[n] for n in names], np.int64)


# ----------------------------------------------------------------------------- 模型
class Net:
    def __init__(self, sizes: list[int], dropout: float, seed: int):
        rng = np.random.default_rng(seed)
        self.W, self.b = [], []
        for i, (fan_in, fan_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            scale = np.sqrt(2.0 / fan_in) if i < len(sizes) - 2 else np.sqrt(1.0 / fan_in)
            self.W.append((rng.standard_normal((fan_in, fan_out)) * scale).astype(np.float32))
            self.b.append(np.zeros(fan_out, np.float32))
        self.dropout = dropout
        self.m = [np.zeros_like(w) for w in self.W] + [np.zeros_like(b) for b in self.b]
        self.v = [np.zeros_like(w) for w in self.W] + [np.zeros_like(b) for b in self.b]
        self.t = 0

    def params(self):
        return self.W + self.b

    def forward(self, x: np.ndarray, train: bool = False):
        acts = [x]
        z = x
        masks = []
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            z = z @ w + b
            last = i == len(self.W) - 1
            if not last:
                z = np.maximum(z, 0)
                if train and self.dropout > 0:
                    mask = (np.random.random(z.shape) > self.dropout).astype(np.float32) / (1 - self.dropout)
                    z = z * mask
                    masks.append(mask)
                else:
                    masks.append(None)
            acts.append(z)
        return z, acts, masks

    def backward(self, x, acts, masks, w_sample: np.ndarray, y: np.ndarray):
        p = softmax(acts[-1])
        g = p.copy()
        g[np.arange(len(y)), y] -= 1.0
        g *= w_sample[:, None] / w_sample.sum()
        gW, gb = [], []
        for i in reversed(range(len(self.W))):
            gW.append(acts[i].T @ g)
            gb.append(g.sum(axis=0))
            if i > 0:
                g = g @ self.W[i].T
                relu = (acts[i] > 0).astype(np.float32)
                g *= relu
                if masks[i - 1] is not None:
                    g *= masks[i - 1]
        return gW[::-1], gb[::-1]

    def step(self, gW, gb, lr, wd):
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        params, grads = self.params(), gW + gb
        for i, (p, gr) in enumerate(zip(params, grads)):
            self.m[i] = b1 * self.m[i] + (1 - b1) * gr
            self.v[i] = b2 * self.v[i] + (1 - b2) * gr * gr
            mh = self.m[i] / (1 - b1 ** self.t)
            vh = self.v[i] / (1 - b2 ** self.t)
            p -= lr * (mh / (np.sqrt(vh) + eps) + wd * p)


def weighted_ce(logits: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    p = softmax(logits)[np.arange(len(y)), y]
    return float(-np.sum(w * np.log(np.clip(p, 1e-9, None))) / w.sum())


def metrics(y: np.ndarray, pred: np.ndarray, classes: list[str]) -> dict:
    K = len(classes)
    cm = np.zeros((K, K), dtype=int)
    np.add.at(cm, (y, pred), 1)
    per = {}
    for i, c in enumerate(classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[c] = {"precision": round(float(prec), 3), "recall": round(float(rec), 3),
                  "f1": round(float(f1), 3), "support": int(cm[i, :].sum())}
    acc = float((y == pred).mean())
    present = [i for i in range(K) if cm[i, :].sum() > 0]
    bal = float(np.mean([cm[i, i] / cm[i, :].sum() for i in present])) if present else 0.0
    return {"accuracy": round(acc, 4), "balanced_accuracy": round(bal, 4),
            "per_class": per, "confusion_matrix_true_rows": cm.tolist()}


# ----------------------------------------------------------------------------- 主流程
def main() -> None:
    ap = argparse.ArgumentParser(description="训练空鼠手势 MLP")
    ap.add_argument("--data", required=True, help="recordings 根目录")
    ap.add_argument("--out", required=True, help="输出目录（必须是新目录）")
    ap.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    ap.add_argument("--splits", default=None, help="splits.json（不填则按 session 名自动划分）")
    ap.add_argument("--n-test", type=int, default=None)
    ap.add_argument("--n-val", type=int, default=None)
    ap.add_argument("--no-onnx", action="store_true")
    ap.add_argument("--no-eval", action="store_true",
                    help="数据不足 3 个 session 时用：全部数据训练、不切验证/测试集。"
                         "这样训出来的模型只能用于上板联调与演示，任何指标都不作数")
    ap.add_argument("--subject", default=None,
                    help="只训练 metadata.subject_wear 等于这个值的 session（换用户时必填）")
    ap.add_argument("--allow-mixed-subjects", action="store_true",
                    help="允许把多个受试者混在一起训练（默认拒绝：换人等于换分布，混训会学到身份）")
    ap.add_argument("--init-from", default=None,
                    help="用已有 model.npz 的权重初始化，再在本用户数据上继续训练（迁移起点）")
    a = ap.parse_args()

    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} 已存在；换一个新目录，避免覆盖上一次结果")
    cfg = load_config(a.config)
    classes_all = list(cfg["classes"])

    sessions = discover(Path(a.data))
    if not sessions:
        raise SystemExit(f"{a.data} 下没有找到 emg.csv + events.csv")

    # 换人检查按身份；P01_wear02..06 是同一人的不同佩戴，不是不同受试者。
    subj = {s.name: subject_of(s) for s in sessions}
    counts = {}
    for v in subj.values():
        counts[v] = counts.get(v, 0) + 1
    print("受试者分布：" + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    if a.subject:
        keep = [s for s in sessions if subj[s.name] == a.subject]
        if not keep:
            raise SystemExit(f"没有 subject_wear={a.subject} 的 session；现有：{list(counts)}")
        sessions = keep
        print(f"  只使用 {a.subject} 的 {len(sessions)} 个 session")
    elif len({re.sub(r"_wear\d+$", "", v) for v in subj.values()}) > 1 and not a.allow_mixed_subjects:
        raise SystemExit(
            "检测到多个受试者：" + str(counts) + "\n"
            "  默认拒绝混训 —— 不同人的电极位置/增益不同，混在一起模型会学'这是谁的手'。\n"
            "  要用哪个人的数据：--subject " + sorted(counts)[0] + "\n"
            "  确实要做多人模型（研究用）：再加 --allow-mixed-subjects")
    if a.no_eval:
        splits = {s.name: "train" for s in sessions}
        print("⚠ --no-eval：全部 session 都进训练，没有验证/测试集。")
        print("  这样只能得到能跑通的模型，不能得到能用的结论；正式结论要等 3 个以上 session。")
    elif a.splits:
        splits = json.loads(Path(a.splits).read_text(encoding="utf-8"))
        missing = [s.name for s in sessions if s.name not in splits]
        if missing:
            raise SystemExit(f"splits.json 缺少这些 session：{missing}")
    else:
        splits = assign_splits(sessions, a.n_test, a.n_val)

    random.seed(cfg["train"]["seed"])
    np.random.seed(cfg["train"]["seed"])

    print("装配窗口 ...")
    Xtr, ntr, st_tr = build_split(cfg, sessions, splits, "train")
    if a.no_eval:
        Xva = nva = Xte = nte = None
        st_va, st_te = {}, {}
        print(f"  train {Xtr.shape[0]}")
    else:
        Xva, nva, st_va = build_split(cfg, sessions, splits, "val")
        Xte, nte, st_te = build_split(cfg, sessions, splits, "test")
        print(f"  train {Xtr.shape[0]}  val {Xva.shape[0]}  test {Xte.shape[0]}")

    # 只在训练集出现过的类别进入模型；配置里有但没采的类会给提示
    classes = [c for c in classes_all if c in set(ntr)]
    dropped = [c for c in classes_all if c not in classes]
    if "rest" not in classes:
        raise SystemExit("训练集没有 rest 窗口：请按采集协议补标 rest 区间")
    if len(classes) < 3:
        raise SystemExit(f"训练集只覆盖 {classes}，至少需要 rest + 2 个动作类")
    if not a.no_eval:
        for split_name, names in (("val", nva), ("test", nte)):
            unknown = sorted(set(names) - set(classes))
            if unknown:
                print(f"  ⚠ {split_name} 集有训练集没出现的类别 {unknown}，这些窗口不参与评估")
    if dropped:
        print(f"  ⚠ 配置里这些类别没有训练窗口，本模型不含它们：{dropped}")

    ytr = encode(ntr, classes)
    if not a.no_eval:
        keep = {"val": np.isin(nva, classes), "test": np.isin(nte, classes)}
        Xva, nva = Xva[keep["val"]], nva[keep["val"]]
        Xte, nte = Xte[keep["test"]], nte[keep["test"]]
        yva, yte = encode(nva, classes), encode(nte, classes)
        if not len(yva) or not len(yte):
            raise SystemExit("过滤未见类别后验证/测试集为空")

    base = Model.load(a.init_from) if a.init_from else None
    if base is not None:
        if list(base.classes) != classes or base.mean.shape != (Xtr.shape[1],):
            raise SystemExit("初始化模型类别/特征维数与本次数据不一致")
        check_preprocessing(base.config, cfg)
        mean, scale = base.mean.copy(), base.scale.copy()
    else:
        mean, scale = Xtr.mean(0), np.maximum(Xtr.std(0), 1e-5)
    Z = lambda X: ((X - mean) / scale).astype(np.float32)
    Xtr = Z(Xtr)
    if not a.no_eval:
        Xva, Xte = Z(Xva), Z(Xte)

    # 类权重：默认 balanced（rest 窗口通常远多于动作）
    counts = np.bincount(ytr, minlength=len(classes)).astype(np.float64)
    if cfg["train"].get("class_weighting") == "balanced":
        cw = counts.sum() / (len(classes) * np.maximum(counts, 1))
    else:
        cw = np.ones(len(classes))
    cw = np.minimum(cw, float(cfg["train"].get("max_class_weight", 6.0)))
    sample_w = cw[ytr].astype(np.float32)

    sizes = [Xtr.shape[1], *cfg["model"]["hidden"], len(classes)]
    net = Net(sizes, float(cfg["model"].get("dropout", 0.0)), cfg["train"]["seed"])
    if a.init_from:
        if not Path(a.init_from).exists():
            raise SystemExit(f"--init-from 指向的文件不存在：{a.init_from}")
        if list(base.classes) != classes:
            raise SystemExit(f"初始化模型的类别 {list(base.classes)} 与本次 {classes} 不一致；"
                             "先统一类别再用 --init-from")
        if (len(base.W) != len(net.W) or len(base.b) != len(net.b)
                or any(a.shape != b.shape for a, b in zip(base.W + base.b, net.W + net.b))):
            raise SystemExit("初始化模型的全部网络层形状必须与本次配置一致")
        net.W = [w.copy() for w in base.W]
        net.b = [b.copy() for b in base.b]
        print(f"  ↳ 用 {a.init_from} 的权重做起点，继续在本用户数据上训练"
              "（保留基座归一化参数，保持初始化函数一致）")
    bs = int(cfg["train"]["batch_size"])
    best, best_state, stale, hist = float("inf"), None, 0, []
    rng = np.random.default_rng(cfg["train"]["seed"])

    for epoch in range(int(cfg["train"]["epochs"])):
        order = rng.permutation(len(Xtr))
        for i in range(0, len(Xtr), bs):
            idx = order[i:i + bs]
            logits, acts, masks = net.forward(Xtr[idx], train=True)
            gW, gb = net.backward(Xtr[idx], acts, masks, sample_w[idx], ytr[idx])
            net.step(gW, gb, float(cfg["train"]["lr"]), float(cfg["train"]["weight_decay"]))
        vl = None
        if Xva is not None:
            vl_logits, _, _ = net.forward(Xva)
            vl = weighted_ce(vl_logits, yva, cw[yva])
        tr_logits, _, _ = net.forward(Xtr)
        tl = weighted_ce(tr_logits, ytr, cw[ytr])
        hist.append({"epoch": epoch + 1, "train_loss": round(tl, 5),
                     **({"val_loss": round(vl, 5)} if vl is not None else {})})
        if vl is not None:
            if vl < best - 1e-6:
                best, stale = vl, 0
                best_state = ([w.copy() for w in net.W], [b.copy() for b in net.b])
            else:
                stale += 1
        if (epoch + 1) % 10 == 0 or epoch == 0:
            tail = f"  val {vl:.4f}  best {best:.4f}" if vl is not None else "  （无验证集）"
            print(f"  epoch {epoch+1:3d}  train {tl:.4f}{tail}")
        if vl is not None and stale >= int(cfg["train"]["patience"]):
            print(f"  早停于 epoch {epoch+1}（验证损失 {int(cfg['train']['patience'])} 轮未改善）")
            break

    if best_state is not None:
        net.W, net.b = best_state
    model = Model(W=net.W, b=net.b, mean=mean, scale=scale, classes=classes, config=cfg)

    if a.no_eval:
        tr_logits, _, _ = net.forward(Xtr)
        report = {
            "classes": classes,
            "dropped_classes": dropped,
            "splits": splits,
            "sessions": {"train": st_tr},
            "window_counts": {"train": int(len(ytr))},
            "class_weight": {c: round(float(w), 3) for c, w in zip(classes, cw)},
            "evaluation": "none (--no-eval)",
            "train_only": metrics(ytr, tr_logits.argmax(1), classes),
            "val": None,
            "test": None,
            "history": hist,
            "config": cfg,
            "warning": ("这个模型是在全部数据上训练的（--no-eval）：同一条数据既训练又展示，"
                        "指标只反映拟合程度，不能用于任何结论；仅适合上板联调与演示。"),
        }
    else:
        test_logits, _, _ = net.forward(Xte)
        test_pred = test_logits.argmax(1)
        val_logits, _, _ = net.forward(Xva)
        val_pred = val_logits.argmax(1)
        report = {
            "classes": classes,
            "dropped_classes": dropped,
            "splits": splits,
            "sessions": {"train": st_tr, "val": st_va, "test": st_te},
            "window_counts": {"train": int(len(ytr)), "val": int(len(yva)), "test": int(len(yte))},
            "class_weight": {c: round(float(w), 3) for c, w in zip(classes, cw)},
            "val": metrics(yva, val_pred, classes),
            "test": metrics(yte, test_pred, classes),
            "history": hist,
            "config": cfg,
            "warning": ("窗口级指标只说明这一层；一次动作能否被稳定触发、每小时误触发几次，"
                        "必须用 evaluate.py 在整段录制上跑事件级指标。"),
        }

    out.mkdir(parents=True)
    model.save(out / "model.npz")
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if a.no_eval:
        print("\n训练集拟合情况（不是测试指标，不要当成绩）：")
        for c in classes:
            m = report["train_only"]["per_class"][c]
            print(f"  {c:20s} P={m['precision']:.3f} R={m['recall']:.3f} n={m['support']}")
        print(f"  accuracy={report['train_only']['accuracy']:.3f}")
    else:
        print("\n测试集（窗口级）：")
        for c in classes:
            m = report["test"]["per_class"][c]
            print(f"  {c:20s} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} "
                  f"n={m['support']}")
        print(f"  accuracy={report['test']['accuracy']:.3f}  "
              f"balanced={report['test']['balanced_accuracy']:.3f}")

    if not a.no_onnx:
        try:
            from export_onnx import export
            err = export(model, cfg, out / "model.onnx")
            print(f"\n已导出 {out/'model.onnx'}（与 numpy 最大误差 {err:.2e}）")
        except ImportError:
            print("\n⚠ 没装 onnx，跳过导出：pip install onnx 后执行 "
                  f"python export_onnx.py --model {out/'model.npz'} --out {out/'model.onnx'}")
        except NotImplementedError as e:
            print(f"\n⚠ 跳过 ONNX 导出：{e}")
    print(f"\n产物在 {out.resolve()}")


if __name__ == "__main__":
    main()
