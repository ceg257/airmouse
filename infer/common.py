"""common.py — 配置、窗口数学、特征提取（训练 / 导出 / 实时推理三处共用）

设计约束全部来自交接文档，任何改动都要同步改 README 的"设备采集窗口"一节：
  * 设备 EMG 500 Hz，每包最多 12 个样本（名义 24 ms），实测块间隔 19/20/29/30 ms
    （BLE 抖动）→ 窗口必须跨好几个包，且不能假设"每次到 12 个样本"。
  * 模型输入是定长尾随窗口（只看过去），长度 window_samples = fs * window_ms / 1000。
  * 特征只在窗口内部计算（去均值 + 前后半段 RMS/平均绝对差分），无非因果滤波，
    因此离线训练和板上实时可以逐位对齐。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# 设备侧常量（来自 rk_protocol.py / Windows采集工具 README，改之前先核对）
DEVICE = {
    "emg_hz": 500,
    "imu_hz": 200,
    "emg_frame_samples": 12,      # 每包最多 12 个 EMG 样本（样本数可能更少，必须按 count 截断）
    "emg_channels": 9,
    "imu_frame_samples": 18,
    "imu_channels": 6,
    "payload_bytes": 225,         # u64 + u8 + int16[12][9] = 8+1+216
    "frame_bytes": 233,           # 8 字节帧头 + 225
    "frames_per_s": 47,           # 交接文档实测
}

EMG_COLS = [f"ch{i}" for i in range(1, 10)]


# ----------------------------------------------------------------------------- 配置
def load_config(path: str | Path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    w = cfg["window"]
    n = round(cfg["device"]["emg_hz"] * w["ms"] / 1000)
    hop = round(cfg["device"]["emg_hz"] * w["hop_ms"] / 1000)
    bins = int(cfg["features"]["bins"])
    if n % bins:
        raise ValueError(f"window_samples={n} 不能被 bins={bins} 整除（ONNX 图用等分 Slice）")
    if hop < 1 or n < 2 * bins:
        raise ValueError("window/hop 配置非法")
    w["window_samples"], w["hop_samples"] = n, hop
    # 训练时生成窗口的步长可以比推理更细，但必须是整数样本
    thop = round(cfg["device"]["emg_hz"] * cfg["train"]["train_hop_ms"] / 1000)
    cfg["train"]["train_hop_samples"] = max(1, thop)
    f = cfg["features"]
    dim = bins * 2 * cfg["device"]["emg_channels"]
    if f.get("bands"):
        dim += len(f["bands"]) * cfg["device"]["emg_channels"]
    if f.get("corr"):
        dim += 2
    f["feature_dim"] = dim
    return cfg


# ----------------------------------------------------------------------------- 前端
def notch(x: np.ndarray, fs: int, hz: float = 50.0, width: float = 2.0) -> np.ndarray:
    """工频陷波（离线、非因果，整段 FFT）。

    数据层实测：ch3 的整段功率 87.7% 在 48–52 Hz，陷波后窗口级 +14.6 点。
    **注意**：这是整段处理，不是因果滤波；部署时必须换成因果 biquad 并与本函数对齐验证。
    """
    if not hz:
        return x
    x = np.asarray(x, dtype=np.float32)
    spec = np.fft.rfft(x, axis=0)
    freqs = np.fft.rfftfreq(len(x), 1.0 / fs)
    band = (freqs >= hz - width) & (freqs <= hz + width)
    if band.any():
        spec[band] = 0.0
    return np.fft.irfft(spec, n=len(x), axis=0).astype(np.float32)


def notch_iir(x: np.ndarray, fs: int, hz: float = 50.0, q: float = 30.0,
              state: tuple | None = None):
    """因果工频陷波（二阶 biquad，直接 II 转置型）。

    与 `notch()`（整段 FFT、非因果）对应：训练可用 FFT，但板上只能用这个。
    `state` 是 (z1, z2)，各为 (C,)，流式处理时跨数据块传递以保持连续。
    返回 (y, state)。
    """
    if not hz:
        return np.asarray(x, dtype=np.float32), state
    x = np.asarray(x, dtype=np.float64)
    w0 = 2.0 * np.pi * float(hz) / float(fs)
    alpha = np.sin(w0) / (2.0 * float(q))
    a0 = 1.0 + alpha
    b0, b1, b2 = 1.0 / a0, -2.0 * np.cos(w0) / a0, 1.0 / a0
    a1, a2 = -2.0 * np.cos(w0) / a0, (1.0 - alpha) / a0
    n, c = x.shape if x.ndim == 2 else (len(x), 1)
    if x.ndim == 1:
        x = x[:, None]
    z1, z2 = state if state is not None else (np.zeros(c), np.zeros(c))
    z1 = np.array(z1, dtype=np.float64); z2 = np.array(z2, dtype=np.float64)
    y = np.empty_like(x)
    for i in range(n):
        xi = x[i]
        yi = b0 * xi + z1
        z1 = b1 * xi - a1 * yi + z2
        z2 = b2 * xi - a2 * yi
        y[i] = yi
    if np.asarray(x).ndim == 1:
        y = y[:, 0]
    return y.astype(np.float32), (z1, z2)


def channel_gain(x: np.ndarray, fs: int, seconds: float = 30.0) -> np.ndarray:
    """每通道增益（用开头 `seconds` 秒的中位绝对幅度估计），用于把绝对幅度变成相对幅度。

    跨佩戴实测：通道增益的块间 CV 中位 0.47（ch6 达 0.66），而特征用的是绝对 log-RMS，
    换一次佩戴"哪一路强"就变了。除以各自的增益后，特征只保留"形状"。
    因果、可部署：板上开机后前 30 秒就能估出来。
    """
    n = min(len(x), max(int(seconds * fs), 1))
    seg = np.asarray(x[:n], dtype=np.float32)
    g = np.median(np.abs(seg), axis=0).astype(np.float32)
    return np.maximum(g, 1.0)          # 下限 1，避免死通道把信号放大成噪声


def preprocessing_signature(cfg: dict) -> dict:
    """Only settings that change the raw-signal -> feature contract."""
    d, w, f = cfg["device"], cfg["window"], cfg["features"]
    hz = float(d.get("notch_hz") or 0)
    mode = d.get("notch_mode", "fft") if hz else None
    gain = bool(f.get("session_gain", False))
    return dict(fs=d["emg_hz"], channels=d["emg_channels"], window_ms=w["ms"],
                bins=f["bins"], notch_hz=hz, notch_mode=mode,
                notch_q=float(d.get("notch_q", 30)) if mode == "iir" else None,
                notch_width=float(d.get("notch_width", 2)) if mode == "fft" else None,
                session_gain=gain, gain_window_s=float(f.get("gain_window_s", 30)) if gain else None)


def check_preprocessing(model_cfg: dict, runtime_cfg: dict) -> None:
    if preprocessing_signature(model_cfg) != preprocessing_signature(runtime_cfg):
        raise ValueError("模型与运行配置的前处理不一致；请使用该模型训练时的配置")


class StreamFrontend:
    """TCP raw blocks -> the same causal IIR frontend used by training/replay.

    FFT notch and whole-session gain cannot be reproduced from a live block;
    reject these settings rather than silently feeding a different distribution.
    """
    def __init__(self, cfg: dict):
        self.cfg = cfg
        if cfg.get("features", {}).get("session_gain", False):
            raise ValueError("TCP暂不支持session_gain；请使用session_gain=false的模型")
        d = cfg["device"]
        if d.get("notch_hz") and d.get("notch_mode", "fft") != "iir":
            raise ValueError("TCP需要notch_mode=iir，与训练配置一致后重训")
        self.reset()

    def reset(self):
        self.state = None

    def process(self, raw: np.ndarray) -> np.ndarray:
        d = self.cfg["device"]
        filtered, self.state = notch_iir(raw, d["emg_hz"],
                                        float(d.get("notch_hz") or 0),
                                        float(d.get("notch_q", 30)), self.state)
        return filtered


def channel_gain_quiet(x: np.ndarray, fs: int, seconds: float = 30.0,
                       frac: float = 0.25, frame_ms: float = 25.0) -> np.ndarray:
    """只用"安静帧"估每通道增益，避免把动作幅度算进基线。

    旧版 `channel_gain` 用开头 30 s 的中位幅度；但引导流程第 2 秒就开始第一个 trial，
    30 s 里有 4 个动作，估出来的增益被动作污染——实测它救回了低幅度的 wear03，
    却把正常的 wear02 从 0.938 拉到 0.762。
    这里先按 25 ms 帧算总能量，取最安静的那 25% 帧，再在这些帧上逐通道取中位幅度。
    """
    x = np.asarray(x, dtype=np.float32)
    n = min(len(x), max(int(seconds * fs), 1))
    seg = x[:n]
    L = max(1, int(round(frame_ms / 1000 * fs)))
    m = len(seg) // L
    if m < 4:
        return channel_gain(x, fs, seconds)
    frames = seg[:m * L].reshape(m, L, -1)
    energy = np.sqrt((frames ** 2).mean(axis=(1, 2)))       # 每帧总能量
    keep = energy <= np.quantile(energy, frac)
    if keep.sum() < 3:
        keep = energy <= np.quantile(energy, 0.5)
    quiet = frames[keep]
    g = np.median(np.abs(quiet).reshape(-1, x.shape[1]), axis=0).astype(np.float32)
    return np.maximum(g, 1.0)


# ----------------------------------------------------------------------------- 特征
def features(x: np.ndarray, bins: int, bands: list | None = None,
             corr: bool = False, fs: int | None = None) -> np.ndarray:
    """x: (T, C) 原始量纲 → 特征向量。

    基础（始终有）：每个 bin 的 log1p(RMS)、log1p(平均相邻绝对差) → bins*2*C 维。
    可选扩展：
      * `bands`：每通道在给定频带内的能量（log1p），需给 `fs` → len(bands)*C 维；
      * `corr`：通道间相关的两个摘要（最强 8 对的平均 |r|、相关矩阵参与率）→ 2 维。

    去均值只在窗口内部进行（因果，不引入窗口外信息）。
    """
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError("features 需要 (T, C)")
    if len(x) % bins:
        raise ValueError(f"窗口长度 {len(x)} 不能被 bins={bins} 整除")
    x = x - x.mean(axis=0, keepdims=True)
    out = []
    for part in np.split(x, bins, axis=0):
        rms = np.sqrt(np.mean(part * part, axis=0))
        wl = np.mean(np.abs(np.diff(part, axis=0)), axis=0)
        out.append(np.log1p(rms))
        out.append(np.log1p(wl))

    if bands:
        if not fs:
            raise ValueError("给了 bands 就必须给 fs")
        n = len(x)
        spec = np.abs(np.fft.rfft(x * np.hanning(n)[:, None], axis=0)) ** 2 / n
        freqs = np.fft.rfftfreq(n, 1.0 / fs)
        for lo, hi in bands:
            sel = (freqs >= lo) & (freqs < hi)
            power = spec[sel].sum(axis=0) if sel.any() else np.zeros(x.shape[1])
            out.append(np.log1p(power))

    if corr:
        with np.errstate(invalid="ignore", divide="ignore"):
            cm = np.corrcoef(x.T)
        cm = np.nan_to_num(cm, nan=0.0)
        iu = np.triu_indices(cm.shape[0], k=1)
        vals = np.sort(np.abs(cm[iu]))[::-1]
        top = float(vals[:8].mean()) if vals.size else 0.0
        lam = np.linalg.eigvalsh(cm)
        lam = np.maximum(lam, 1e-6)
        pr = float((lam.sum() ** 2) / (lam ** 2).sum() / cm.shape[0])
        out.append(np.array([top, pr], dtype=np.float32))

    return np.concatenate(out).astype(np.float32)


def features_batch(windows: np.ndarray, bins: int, bands: list | None = None,
                   corr: bool = False, fs: int | None = None) -> np.ndarray:
    """windows: (N, T, C) → (N, F)。训练时用，逐条与 features() 完全一致。"""
    return np.stack([features(w, bins, bands, corr, fs) for w in windows]).astype(np.float32)


def features_from_cfg(window: np.ndarray, cfg: dict) -> np.ndarray:
    """按 config.features 提取（训练/推理共用，避免两处口径漂移）。"""
    f = cfg["features"]
    return features(window, int(f["bins"]), f.get("bands"), bool(f.get("corr", False)),
                    int(cfg["device"]["emg_hz"]))


# ----------------------------------------------------------------------------- 模型 IO
@dataclass
class Model:
    """纯 numpy 的 36→hidden→K MLP；同一个 dict 也用于写 ONNX。"""

    W: list
    b: list
    mean: np.ndarray
    scale: np.ndarray
    classes: list = field(default_factory=list)
    config: dict = field(default_factory=dict)

    def forward(self, feat: np.ndarray) -> np.ndarray:
        z = (feat - self.mean) / self.scale
        for i, (w, bb) in enumerate(zip(self.W, self.b)):
            z = z @ w + bb
            if i != len(self.W) - 1:
                z = np.maximum(z, 0)
        return z.astype(np.float32)

    def predict(self, x: np.ndarray) -> int:
        return int(np.argmax(self.forward(x)))

    def save(self, path: str | Path) -> None:
        np.savez(
            path,
            **{f"W{i}": w for i, w in enumerate(self.W)},
            **{f"b{i}": b for i, b in enumerate(self.b)},
            mean=self.mean,
            scale=self.scale,
            classes=np.array(self.classes, dtype=object),
            config=np.array(json.dumps(self.config, ensure_ascii=False)),
        )

    @staticmethod
    def load(path: str | Path) -> "Model":
        z = np.load(path, allow_pickle=True)
        keys = sorted(k for k in z.files if k.startswith("W"))
        return Model(
            W=[z[k] for k in keys],
            b=[z[f"b{i}"] for i in range(len(keys))],
            mean=z["mean"],
            scale=z["scale"],
            classes=list(z["classes"]),
            config=json.loads(str(z["config"])),
        )


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)
