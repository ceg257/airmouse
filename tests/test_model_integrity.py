"""固定模型版本完整性测试：加载模型、校验 manifest、检查类别。"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "infer"))

from common import load_config          # noqa: E402
from infer_realtime import Predictor    # noqa: E402

MODEL_DIR = ROOT / "models" / "mlp_v3_20261207_v1"


def canon(p: Path) -> str:
    b = p.read_bytes()
    if p.suffix.lower() not in {".npz", ".pt", ".bin"}:
        b = b.replace(b"\r\n", b"\n")
    return hashlib.sha256(b).hexdigest()


def main() -> int:
    man = json.loads((MODEL_DIR / "manifest.json").read_text(encoding="utf-8"))
    fails = []
    for rel, sha in man.get("sha256", {}).items():
        p = MODEL_DIR / rel
        if not p.exists() or canon(p) != sha:
            fails.append(f"hash mismatch: {rel}")
    cfg = load_config(MODEL_DIR / "config.json")
    pred = Predictor(MODEL_DIR / "model.npz", cfg)
    expect = ["rest", "index_click", "middle_click", "pinch", "clutch_thumb_ring", "other"]
    if pred.classes != expect:
        fails.append(f"classes={pred.classes}")
    dec = cfg.get("decision", {})
    if dec.get("conf_min") != 0.85 or dec.get("refractory_ms") != 1200:
        fails.append(f"decode config changed: {dec}")
    print("PASS" if not fails else "FAIL")
    for f in fails:
        print(" -", f)
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
