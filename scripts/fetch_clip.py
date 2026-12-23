"""Download the pinned DimOS CLIP archive and publish a verified cache atomically."""

import argparse
import fcntl
import hashlib
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
REF = "102f11bb0aa952b3cebc4491c5ed3f21"
LENGTH = 392327708
DEFAULT_URL = "https://dimos-data.s3.us-east-2.amazonaws.com"
FILES = {
    name: digest
    for digest, name in (
        row.split() for row in (ROOT / "scripts/clip.sha256").read_text().splitlines()
    )
}


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(folder):
    for name, digest in FILES.items():
        file = folder / name
        if not file.is_file() or checksum(file) != digest:
            raise RuntimeError(f"CLIP 资源缺失或校验失败 · {file}")


def download(part):
    base = os.environ.get("DIMOS_DATA_URL", DEFAULT_URL).rstrip("/")
    if not part.exists() or part.stat().st_size < LENGTH:
        subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--proto",
                "=https",
                "--retry",
                "4",
                "--connect-timeout",
                "30",
                "--continue-at",
                "-",
                "--progress-bar",
                "--output",
                str(part),
                f"{base}/{REF}.tar.gz",
            ],
            check=True,
        )
    if part.stat().st_size != LENGTH or not checksum(part).startswith(REF):
        if part.stat().st_size >= LENGTH:
            part.unlink()
        raise RuntimeError("CLIP 压缩包未通过校验，请重试。")


def unpack(part, stage):
    model = stage / "models_clip"
    model.mkdir()
    with tarfile.open(part, "r|gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if path.parent != PurePosixPath("models_clip") or path.name not in FILES:
                continue
            if not member.isfile() or member.size > 610_000_000:
                raise RuntimeError(f"异常的 CLIP 文件 · {member.name}")
            with (
                archive.extractfile(member) as src,
                (model / path.name).open("xb") as out,
            ):
                shutil.copyfileobj(src, out, 1024 * 1024)
    verify(model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    store = Path(os.environ.get("DIMOS_CACHE", ROOT / ".runtime/cache")) / "dimos/data"
    target = store / REF
    if check:
        verify(target / "models_clip")
    else:
        store.mkdir(parents=True, exist_ok=True)
        with (store / f".{REF}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if target.exists():
                try:
                    verify(target / "models_clip")
                except RuntimeError as exc:
                    raise RuntimeError(
                        f"请备份并移走不完整的缓存 {target}，再重新安装。"
                    ) from exc
            else:
                part = store / f".{REF}.tar.gz.part"
                download(part)
                with tempfile.TemporaryDirectory(dir=store) as temp:
                    stage = Path(temp) / REF
                    stage.mkdir()
                    unpack(part, stage)
                    stage.rename(target)
                part.unlink()
    print(f"CLIP · {len(FILES)} 个文件校验通过")


if __name__ == "__main__":
    main()
