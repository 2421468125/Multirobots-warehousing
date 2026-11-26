"""Stage the pinned RWARE and Gym sources without changing the uv environment.

Run from the project root with:
    uv run --python .venv/Scripts/python.exe python training/setup_paper_env.py

The optional argument is a path to another local robotic-warehouse checkout.
Gym 0.18.0 has legacy package metadata; only its original Python package is
needed here. Extract the hash-pinned sdist rather than installing its old pins
for cloudpickle, Pillow, etc. RWARE uses the project's existing NumPy,
NetworkX, cloudpickle, and (when rendering) pyglet and six.
"""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "paper_env_vendor"
WAREHOUSE = VENDOR / "robotic-warehouse"
COMMIT = "d1c3e87bcd8381847c9f77171d8cab71e3ee8987"
GYM = VENDOR / "gym-0.18.0"
GYM_URL = (
    "https://files.pythonhosted.org/packages/26/f2/"
    "e7ee20bf02b2d02263becba1c5ec4203fef7cfbd57759e040e51307173f4/gym-0.18.0.tar.gz"
)
GYM_SHA256 = "a0dcd25c1373f3938f4cb4565f74f434fba6faefb73a42d09c9dddd0c08af53e"


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def setup(source):
    VENDOR.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=VENDOR) as temp:
        staging = Path(temp)
        if not WAREHOUSE.exists():
            resolved = git(source, "rev-parse", "--verify", f"{COMMIT}^{{commit}}")
            if resolved != COMMIT:
                raise RuntimeError(f"Legacy source did not resolve to {COMMIT}")
            clone = staging / WAREHOUSE.name
            git(ROOT, "clone", "--local", "--no-hardlinks", "--no-checkout", "--", str(source), str(clone))
            git(clone, "-c", "core.autocrlf=false", "checkout", "--detach", COMMIT)
            clone.rename(WAREHOUSE)
        if git(WAREHOUSE, "rev-parse", "HEAD") != COMMIT or git(
            WAREHOUSE, "status", "--porcelain", "--untracked-files=no"
        ):
            raise RuntimeError(f"Expected an unmodified checkout of {COMMIT} at {WAREHOUSE}")

        if not GYM.exists():
            with urlopen(GYM_URL, timeout=30) as response:
                archive = response.read()
            if sha256(archive).hexdigest() != GYM_SHA256:
                raise RuntimeError("Gym 0.18.0 source archive checksum mismatch")
            with tarfile.open(fileobj=BytesIO(archive), mode="r:gz") as contents:
                contents.extractall(staging, filter="data")
            (staging / GYM.name).rename(GYM)

    print(f"RWARE {COMMIT}: {WAREHOUSE}")
    print(f"Gym 0.18.0 source: {GYM}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=ROOT / "robotic-warehouse")
    setup(parser.parse_args().source.resolve())
