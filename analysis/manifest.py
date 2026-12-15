"""Hash portable evidence bytes, normalizing only Git text line endings."""

from hashlib import sha256
from pathlib import Path
import json

BASE = Path("experiments/mission")


def digest(path):
    data = path.read_bytes()
    if path.suffix != ".zip":
        data = data.replace(b"\r\n", b"\n")
    return sha256(data).hexdigest()


def export():
    return {
        f.relative_to(BASE).as_posix(): digest(f)
        for f in sorted(BASE.rglob("*"))
        if f.is_file() and f.name != "hashes.json"
    }


if __name__ == "__main__":
    (BASE / "hashes.json").write_bytes((json.dumps(export(), indent=2) + "\n").encode())
