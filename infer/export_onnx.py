"""export_onnx.py — 把特征 + MLP 烘成单个 ONNX（输入原始 EMG 窗口，输出 logits）

为什么要连特征一起导出：板上只需要"喂 100×9 的原始窗口"，不需要再实现一遍
去均值 / RMS / 差分；训练与部署的特征因此逐位一致，不存在两份实现漂移的问题。

输入  emg   float32 (1, 100, 9)   原始 int16 量纲的 EMG 尾随窗口
输出  logits float32 (1, K)       未做 softmax
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from common import Model, check_preprocessing, features


def build(model: Model, cfg: dict):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    T = cfg["window"]["window_samples"]
    C = cfg["device"]["emg_channels"]
    bins = cfg["features"]["bins"]
    L = T // bins

    nodes, inits = [], []
    counter = [0]

    def name(prefix):
        counter[0] += 1
        return f"{prefix}_{counter[0]}"

    def const(arr, prefix="c"):
        n = name(prefix)
        inits.append(numpy_helper.from_array(np.asarray(arr, dtype=np.float32), n))
        return n

    def consti(arr, prefix="i"):
        """Slice 的 starts/ends/axes 必须是 int64，否则 ORT 报 INVALID_GRAPH。"""
        n = name(prefix)
        inits.append(numpy_helper.from_array(np.asarray(arr, dtype=np.int64), n))
        return n

    def node(op, inputs, out, **kw):
        nodes.append(helper.make_node(op, inputs, [out], name=out, **kw))
        return out

    x = "emg"
    m = node("ReduceMean", [x], name("mean"), axes=[1], keepdims=1)
    centered = node("Sub", [x, m], name("centered"))

    parts = []
    for b in range(bins):
        # 输入是 (batch, T, C)：时间轴是 1，按 bin 等分切片
        sl = node("Slice", [centered, consti([b * L], "s0"), consti([(b + 1) * L], "s1"),
                            consti([1], "sax")], name(f"part{b}"))
        sq = node("Mul", [sl, sl], name(f"sq{b}"))
        rms = node("Sqrt", [node("ReduceMean", [sq], name(f"rmsm{b}"), axes=[1], keepdims=1)],
                   name(f"rms{b}"))
        a = node("Slice", [sl, consti([1], "d0"), consti([L], "d1"), consti([1], "dax")],
                 name(f"a{b}"))
        c = node("Slice", [sl, consti([0], "e0"), consti([L - 1], "e1"), consti([1], "eax")],
                 name(f"c{b}"))
        d = node("Abs", [node("Sub", [c, a], name(f"diff{b}"))], name(f"abs{b}"))
        wl = node("ReduceMean", [d], name(f"wlm{b}"), axes=[1], keepdims=1)
        for t in (rms, wl):
            one = const([1.0], "one")
            parts.append(node("Log", [node("Add", [t, one], name(f"p1_{t}"))], name(f"log_{t}")))

    cat = node("Concat", parts, name("feat3d"), axis=1)
    flat = node("Flatten", [cat], name("feat"), axis=1)
    norm = node("Div", [node("Sub", [flat, const(model.mean, "mu")], name("fc")),
                        const(model.scale, "sd")], name("fn"))

    z = norm
    for i, (w, b) in enumerate(zip(model.W, model.b)):
        g = node("Gemm", [z, const(w, f"W{i}"), const(b, f"b{i}")], name(f"fc{i}"), transB=0)
        z = node("Relu", [g], name(f"relu{i}")) if i != len(model.W) - 1 else g

    graph = helper.make_graph(
        nodes, "airmouse_mlp",
        [helper.make_tensor_value_info("emg", TensorProto.FLOAT, [1, T, C])],
        [helper.make_tensor_value_info(z, TensorProto.FLOAT, [1, len(model.classes)])],
        inits,
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)],
                          producer_name="airmouse-gesture-mlp")
    m.ir_version = 8
    m.metadata_props.add(key="config", value=json.dumps(cfg, ensure_ascii=False))
    m.metadata_props.add(key="classes", value=json.dumps(model.classes, ensure_ascii=False))
    m.metadata_props.add(key="window_ms", value=str(cfg["window"]["ms"]))
    m.metadata_props.add(key="hop_ms", value=str(cfg["window"]["hop_ms"]))
    m.metadata_props.add(key="emg_hz", value=str(cfg["device"]["emg_hz"]))
    onnx.checker.check_model(m)
    return m


def export(model: Model, cfg: dict, out: Path, check: bool = True) -> float:
    check_preprocessing(model.config, cfg)
    if cfg["features"].get("bands") or cfg["features"].get("corr"):
        raise NotImplementedError(
            "扩展特征（频带能量 / 通道相关）的 ONNX 图尚未实现；"
            "先用 --no-onnx 训练，部署版导出待补（见研究/13 待办）")
    m = build(model, cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    import onnx
    onnx.save(m, str(out))
    return verify(model, cfg, out) if check else float("nan")


def verify(model: Model, cfg: dict, onnx_path: Path, n: int = 8) -> float:
    """用随机窗口对比 numpy 与 ORT 的输出，返回最大绝对误差。"""
    import onnxruntime as ort

    T = cfg["window"]["window_samples"]
    rng = np.random.default_rng(0)
    x = (rng.standard_normal((n, T, 9)) * 800).astype(np.float32)
    ref = np.stack([model.forward(features(w, cfg["features"]["bins"])) for w in x])
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = np.stack([sess.run(None, {"emg": w[None]})[0][0] for w in x])
    err = float(np.max(np.abs(ref - got)))
    if err > 1e-3:
        raise AssertionError(f"ONNX 与 numpy 输出不一致，max|diff|={err:.3e}")
    return err


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="把 model.npz 导出为单输入 ONNX")
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from common import load_config
    cfg = load_config(a.config)
    mdl = Model.load(a.model)
    err = export(mdl, cfg, Path(a.out))
    print(f"已导出 {a.out}（与 numpy 最大误差 {err:.2e}）")
