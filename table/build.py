"""Builds trix.html: the whole table in one file, with nothing to install.

Needs Rust with the target wasm32-unknown-unknown.
"""

import base64
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent.parent
PAGE = ROOT / "table" / "page"
TARGET = "wasm32-unknown-unknown"


def engine() -> str:
    """The rules and the bot as WebAssembly, in base64."""
    build = ["cargo", "build", "--quiet", "--package", "trix-table", "--profile", "page"]
    # Every browser since 2023 can work on several numbers at once. The networks need that to be fast.
    flags = {"RUSTFLAGS": "-C target-feature=+simd128"}
    subprocess.run([*build, "--target", TARGET], cwd=ROOT, env=os.environ | flags, check=True)
    return base64.b64encode((ROOT / "target" / TARGET / "page" / "trix_table.wasm").read_bytes()).decode()


def included(match: re.Match) -> str:
    name = match["name"]
    return engine() if name == "engine" else (PAGE / name).read_text().strip()


def main():
    include = r"(/\*|<!--) include (?P<name>\S+) (\*/|-->)"
    page = re.sub(include, included, (PAGE / "index.html").read_text())
    (ROOT / "trix.html").write_text(page)
    print(f"trix.html: {len(page) // 1024} kB")


if __name__ == "__main__":
    main()
