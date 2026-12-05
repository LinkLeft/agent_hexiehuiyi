import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4


def digest(value) -> str:
    if not isinstance(value, bytes):
        value = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(value).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid4().hex + ".part")
    try:
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def relative_path(root, name):
    root = Path(root).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError("路径超出当前转换任务")
    return path


def byte_size(root):
    return sum(p.stat().st_size for p in Path(root).rglob("*") if p.is_file())


def tree_digest(root):
    return digest([(p.relative_to(root).as_posix(), digest(p.read_bytes()))
                   for p in sorted(Path(root).rglob("*")) if p.is_file()])
