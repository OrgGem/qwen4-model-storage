"""Publish Qwen4 GGUF ranges as scratch OCI images and restore verified files."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import time

MODEL = "unsloth/Qwen4-35B-A3B-GGUF"
HUB = "https://huggingface.co"
FILES = (
    "UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
    "UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf",
    "mmproj-F16.gguf",
)
SOURCE = "https://github.com/" + os.getenv("GITHUB_REPOSITORY", "OrgGem/qwen4-model-storage")
CURL = ["curl", "-fsSL", "--retry", "4", "--connect-timeout", "30", "--max-time", "1200"]


def fetch(url, *options):
    result = subprocess.run([*CURL, *options, url], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"{url}: {result.stderr.strip()}")
    return result.stdout.strip()


def digest(path, whole=None):
    part = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(4 * 1024 * 1024), b""):
            part.update(block)
            if whole is not None:
                whole.update(block)
    return part.hexdigest()


def push(image, path, license_file, *, local=False):
    """Pack a single uncompressed layer. No Docker daemon or image cache needed."""
    layer = path.parent / "layer.tar"
    with tarfile.open(layer, "w", format=tarfile.USTAR_FORMAT) as archive:
        for entry in (path, license_file):
            info = tarfile.TarInfo(entry.name)
            info.size = entry.stat().st_size
            with entry.open("rb") as src:
                archive.addfile(info, src)
    layer_id = "sha256:" + digest(layer)
    config = {
        "architecture": "amd64", "os": "linux",
        "rootfs": {"type": "layers", "diff_ids": [layer_id]},
        "config": {"Labels": {"org.opencontainers.image.source": SOURCE}},
    }
    (path.parent / "config.json").write_text(json.dumps(config))
    command = [
        "oras", "push", "--image-spec", "v1.0", "--config",
        "config.json:application/vnd.oci.image.config.v1+json",
        "--annotation", "org.opencontainers.image.source=" + SOURCE,
        "--export-manifest", "image.json", image,
        "layer.tar:application/vnd.oci.image.layer.v1.tar",
    ]
    if local:
        # Keep at most two copies of one part on the GitHub runner.
        if path.name == "chunk":
            path.unlink()
        with tempfile.TemporaryDirectory(dir=path.parent) as layout:
            subprocess.run([*command, "--oci-layout-path", layout], cwd=path.parent, check=True)
            blob = Path(layout) / "blobs" / "sha256" / layer_id.split(":")[1]
            if "sha256:" + digest(blob) != layer_id:
                raise ValueError(f"Invalid local layer for {image}")
        layer.unlink()
        return "sha256:" + digest(path.parent / "image.json")

    for attempt in range(3):
        if subprocess.run(command, cwd=path.parent).returncode == 0:
            break
        if attempt == 2:
            raise SystemExit(f"Push failed for {image}. Try a smaller part_mb.")
        time.sleep(10 * (attempt + 1))
    layer.unlink()
    return "sha256:" + digest(path.parent / "image.json")


def source(revision, work):
    if not re.fullmatch(r"main|[0-9a-f]{40}", revision):
        raise ValueError("Expected main or a full Hugging Face commit SHA")
    url = f"{HUB}/api/models/{MODEL}/revision/{revision}?blobs=true"
    meta = json.loads(fetch(url))
    commit = meta["sha"]
    if not re.fullmatch(r"[0-9a-f]{40}", commit) or revision not in ("main", commit):
        raise ValueError("Unexpected model revision")
    entries = {s["rfilename"]: s for s in meta["siblings"]}
    for name in FILES:
        lfs = entries.get(name, {}).get("lfs", {})
        if not re.fullmatch(r"[0-9a-f]{64}", lfs.get("sha256", "")) or lfs.get("size", 0) <= 0:
            found = [p for p in entries if "IQ2_XS" in p or "mmproj" in p]
            raise ValueError(f"Missing file or LFS metadata for {name} at {commit}. Candidates: {found}")
    base = f"{HUB}/{MODEL}/resolve/{commit}"
    print(f"Source {MODEL} at {commit}", flush=True)
    license_file = work / "LICENSE"
    fetch(f"{base}/LICENSE", "-o", license_file)
    return commit, entries, base


def download(url, chunk, start, end, size):
    length = end - start + 1
    # curl also checks the size of the Hub redirect body before following it.
    result = fetch(
        url, "--range", f"{start}-{end}", "--max-filesize", str(max(length, 65536)),
        "-o", chunk, "-w", "%{response_code} %header{content-range}",
    )
    if result != f"206 bytes {start}-{end}/{size}" and not (length == size and result == "200"):
        raise ValueError(f"{url} requested bytes {start}-{end}/{size}, got {result}")
    if chunk.stat().st_size != length:
        raise ValueError(f"Wrong length for {url} at {start}")


def check_source(revision, work):
    """Check filenames, upstream hashes, GGUF headers and ranged access on the runner."""
    commit, entries, base = source(revision, work)
    sample = work / "sample"
    for name in FILES:
        size = entries[name]["lfs"]["size"]
        download(f"{base}/{name}", sample, 0, 1023, size)
        if sample.read_bytes()[:4] != b"GGUF":
            raise ValueError(f"Missing GGUF header in {name}")
        download(f"{base}/{name}", sample, size - 1024, size - 1, size)
        print(f"::notice::Verified ranges for {name} ({size} bytes, revision {commit})")


def build(repo, revision, part_size, work, *, local=False):
    commit, entries, base = source(revision, work)
    license_file = work / "LICENSE"
    tag = f"ud-iq2-xs-{commit[:12]}-{part_size // 1_000_000}mb"
    index = {"model": MODEL, "revision": commit, "files": {}}
    chunk = work / "chunk"
    for number, name in enumerate(FILES, 1):
        lfs = entries[name]["lfs"]
        size = lfs["size"]
        parts = []
        whole = hashlib.sha256()
        for i, start in enumerate(range(0, size, part_size), 1):
            end = min(start + part_size, size) - 1
            length = end - start + 1
            print(f"{name} bytes {start}-{end}/{size}", flush=True)
            download(f"{base}/{name}", chunk, start, end, size)
            sha = digest(chunk, whole)
            if end + 1 == size and whole.hexdigest() != lfs["sha256"]:
                raise ValueError(f"Hugging Face SHA-256 mismatch for {name}")
            part_tag = f"{tag}-f{number}-p{i:03d}"
            image_id = push(f"{repo}:{part_tag}", chunk, license_file, local=local)
            parts.append({"tag": part_tag, "digest": image_id, "size": length, "sha256": sha})
            chunk.unlink(missing_ok=True)
        print(f"::notice::Verified {name}: {len(parts)} images, SHA-256 {whole.hexdigest()}")
        index["files"][name] = {"size": size, "sha256": lfs["sha256"], "parts": parts}

    # Only advertise a complete set after all three upstream SHA-256 checks.
    manifest = work / "manifest.json"
    manifest.write_text(json.dumps(index, indent=2) + "\n")
    index_id = push(f"{repo}:{tag}", manifest, license_file, local=local)
    if local:
        print("::notice::Verified temporary OCI images and index. No registry upload.")
        return
    report = (f"### Qwen4 UD-IQ2_XS + mmproj-F16\n\nSource: {MODEL} @ `{commit}`\n\n"
              f"Index: `{repo}:{tag}`\n\n"
              f"```bash\npython3 scripts/model_images.py restore {repo}@{index_id} "
              "/mnt/nvme/models/Qwen4-35B-A3B\n```\n")
    print(report)
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
            summary.write(report)


def repository(image):
    return image.split("@", 1)[0] if "@" in image else image.rsplit(":", 1)[0]


def pull_layer(image, work):
    """Resolve the image, then download and verify only its data layer."""
    raw = subprocess.check_output(["oras", "manifest", "fetch", image])
    if "@" in image and image.split("@", 1)[1] != "sha256:" + hashlib.sha256(raw).hexdigest():
        raise ValueError("Invalid image manifest digest")
    manifest = json.loads(raw)
    (layer,) = manifest["layers"]
    repo = repository(image)
    path = work / "layer.tar"
    subprocess.run(["oras", "blob", "fetch", "-o", path, repo + "@" + layer["digest"]], check=True)
    if "sha256:" + digest(path) != layer["digest"]:
        raise ValueError("Invalid OCI layer digest")
    return tarfile.open(path, "r:")


def restore(image, dest, work):
    with pull_layer(image, work) as archive:
        index = json.load(archive.extractfile("manifest.json"))
        license_bytes = archive.extractfile("LICENSE").read()
    if index["model"] != MODEL or set(index["files"]) != set(FILES):
        raise ValueError("Unexpected model or files")
    repo = repository(image)
    dest.mkdir(parents=True, exist_ok=True)
    license_file = dest / "Qwen4-LICENSE"
    if not license_file.exists():
        license_file.write_bytes(license_bytes)
    for name in FILES:
        entry = index["files"][name]
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if digest(target) != entry["sha256"]:
                raise FileExistsError(f"Refusing to replace {target} with different content")
            print(f"Already verified {target}")
            continue
        # Keep incomplete files out of the mounted model paths.
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            partial = Path(tmp) / "partial"
            with partial.open("wb") as output:
                for part in entry["parts"]:
                    print(f"Restoring {part['tag']}", flush=True)
                    if not re.fullmatch(r"sha256:[0-9a-f]{64}", part["digest"]):
                        raise ValueError("Invalid part reference")
                    with pull_layer(repo + "@" + part["digest"], work) as archive:
                        src = archive.extractfile("chunk")
                        sha = hashlib.sha256()
                        length = 0
                        for block in iter(lambda: src.read(4 * 1024 * 1024), b""):
                            output.write(block)
                            sha.update(block)
                            length += len(block)
                        if length != part["size"] or sha.hexdigest() != part["sha256"]:
                            raise ValueError(f"Invalid part {part['tag']}")
            if partial.stat().st_size != entry["size"] or digest(partial) != entry["sha256"]:
                raise ValueError(f"Invalid reconstructed file {name}")
            partial.chmod(0o644)
            os.link(partial, target)
        print(f"Verified {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    commands.add_parser("verify")
    package = commands.add_parser("publish")
    package.add_argument("repo")
    package.add_argument("--revision", default="main")
    package.add_argument("--part-mb", type=int, default=4800)
    fetch = commands.add_parser("restore")
    fetch.add_argument("image")
    fetch.add_argument("dest", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        if args.command == "check":
            check_source("main", Path(tmp))
        elif args.command == "verify":
            build("local/qwen4", "main", 4_800_000_000, Path(tmp), local=True)
        elif args.command == "publish":
            if not 500 <= args.part_mb <= 4800:
                parser.error("--part-mb must be between 500 and 4800")
            build(args.repo, args.revision, args.part_mb * 1_000_000, Path(tmp))
        else:
            restore(args.image, args.dest, Path(tmp))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        if os.getenv("GITHUB_ACTIONS") == "true":
            message = str(exc).replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
            print(f"::error::{type(exc).__name__}: {message}", file=sys.stderr)
        raise
