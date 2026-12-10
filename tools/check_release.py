"""发布包完整性校验（纯哈希，不需要 torch）。

用法：
    python tools/check_release.py releases/20261208-tcn-shadow
支持两种 manifest：
  * {"sha256": {path: hash}}       扁平 path→sha256
  * {"sha256": [path, ...]}        仅文件清单（无法校验哈希，只检查存在）
文本文件哈希按原始字节比较；若失败，再按 CRLF→LF 归一化比较并提示换行符差异。
"""
import hashlib
import json
import sys
from pathlib import Path


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha256_lf(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    d = Path(sys.argv[1])
    man_path = d / "manifest.json"
    if not man_path.exists():
        print(f"FAIL 缺少 manifest: {man_path}")
        return 1
    man = json.loads(man_path.read_text(encoding="utf-8-sig"))
    entries = man.get("sha256")
    if entries is None:
        # 扁平格式：top-level 就是 path -> sha256
        if man and all(isinstance(v, str) and len(v) == 64 for v in man.values()):
            entries = man
        else:
            print("FAIL manifest 没有 sha256 字段")
            return 1
    fails, notes = [], []
    if isinstance(entries, list):
        for rel in entries:
            p = d / rel.replace("\\", "/")
            if not p.exists():
                fails.append(f"缺文件: {rel}")
        print(f"INFO 该 manifest 只有文件清单（{len(entries)} 项），无哈希可验")
    else:
        for rel, want in entries.items():
            p = d / rel.replace("\\", "/")
            if not p.exists():
                fails.append(f"缺文件: {rel}")
            elif sha256(p) == want:
                continue
            elif sha256_lf(p) == want:
                notes.append(f"换行符差异: {rel}")
            else:
                fails.append(f"哈希不符: {rel}")
    for n in notes:
        print("NOTE", n)
    print("PASS" if not fails else "FAIL")
    for f in fails:
        print(" -", f)
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
