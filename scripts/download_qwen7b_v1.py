"""Download the official 7B checkpoint to its own directory, with resume/retries."""
import argparse
import errno
from fnmatch import fnmatch
import json
import math
import os
from pathlib import Path
import shutil
import time

MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
DEFAULT = "/root/autodl-tmp/pretrained_models/Qwen2.5-VL-7B-Instruct"
ALLOW_PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"]
GIB = 1024 ** 3


def reusable_bytes(root, sibling):
    """Credit only cache entries that the installed Hub can reuse for this etag."""
    size = sibling.size
    lfs = getattr(sibling, "lfs", None)
    etag = lfs.get("sha256") if lfs else getattr(sibling, "blob_id", None)
    if not etag:
        return 0
    file = root / sibling.rfilename
    metadata = root / ".cache/huggingface/download" / (sibling.rfilename + ".metadata")
    if file.is_file() and file.stat().st_size == size and metadata.is_file():
        try:
            _, local_etag, timestamp = metadata.read_text(encoding="utf-8").splitlines()[:3]
            # Same etag and unmodified local file: Hub accepts it across revisions.
            if local_etag == etag and file.stat().st_mtime - 1 <= float(timestamp):
                return size
        except (ValueError, UnicodeError):
            pass
    try:
        # Construct paths without get_local_download_paths(), which creates folders.
        # Using the installed Hub's method also handles its hashed partial filenames.
        from huggingface_hub._local_folder import LocalDownloadFilePaths
    except ImportError:
        return 0  # Unknown Hub cache layout: conservatively allow for a fresh download.
    paths = LocalDownloadFilePaths(file_path=file, metadata_path=metadata,
                                   lock_path=metadata.with_suffix(".lock"))
    partial = paths.incomplete_path(etag)
    if partial.is_file() and 0 < partial.stat().st_size <= size:
        return partial.stat().st_size
    return 0


def preflight_space(directory, info, reserve_bytes=GIB):
    """Read-only capacity estimate for the exact files snapshot_download will select."""
    root = Path(directory)
    total = reused = 0
    for sibling in info.siblings or []:
        name = sibling.rfilename
        if not any(fnmatch(name, pattern) for pattern in ALLOW_PATTERNS):
            continue
        if (name.startswith("/") or "\\" in name or ":" in name
                or any(part in ("", ".", "..") for part in name.split("/"))):
            raise ValueError(f"Unsafe filename in Hub metadata: {name}")
        if not isinstance(sibling.size, int) or sibling.size < 0:
            raise ValueError(f"Missing file size in Hub metadata: {name}")
        total += sibling.size
        reused += reusable_bytes(root, sibling)
    if total <= 0:
        raise ValueError("Hub metadata contains no downloadable model files")
    probe = root.resolve()
    while not probe.exists():
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    remaining = total - reused
    report = {"total_bytes": total, "reusable_bytes": reused,
              "remaining_download_bytes": remaining, "reserve_bytes": reserve_bytes,
              "free_bytes": free, "shortfall_bytes": max(0, remaining + reserve_bytes - free)}
    print("7B download disk check: " + json.dumps(report), flush=True)
    if report["shortfall_bytes"]:
        raise OSError(errno.ENOSPC,
                      f"7B download needs {remaining / GIB:.2f} GiB more plus "
                      f"{reserve_bytes / GIB:.2f} GiB reserve; only {free / GIB:.2f} GiB free "
                      f"on {probe} (shortfall {report['shortfall_bytes'] / GIB:.2f} GiB). "
                      "Keep the model directory and its .cache for resume; free space or expand the disk first.")
    return report


def capacity_error(error):
    """Find ENOSPC/quota errors even if a download worker wraps the original error."""
    pending, seen = [error], set()
    codes = {errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)}
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, OSError) and current.errno in codes:
            return True
        pending.extend(cause for cause in (current.__cause__, current.__context__) if cause is not None)
    return False


def validate(directory):
    root = Path(directory)
    required = ("config.json", "preprocessor_config.json", "tokenizer_config.json", "tokenizer.json",
                "vocab.json", "merges.txt", "model.safetensors.index.json")
    for name in required:
        if not (root / name).is_file() or not (root / name).stat().st_size:
            raise FileNotFoundError(f"Missing or empty 7B model file: {root / name}")
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "qwen2_5_vl" or config.get("hidden_size") != 3584:
        raise ValueError("This is not the official 7B architecture; refusing to reuse/overwrite another model")
    index = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))
    mapping = index.get("weight_map")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("7B weight index has no weight_map")
    total = 0
    for name in set(mapping.values()):
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError("Unsafe weight filename in the 7B index")
        file = root / name
        if not file.is_file() or not file.stat().st_size:
            raise FileNotFoundError(f"Missing or empty 7B weight shard: {file}")
        total += file.stat().st_size
    if index.get("metadata", {}).get("total_size", 0) > total:
        raise ValueError("7B shard sizes are smaller than the indexed tensor bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=DEFAULT)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--attempts", type=int, default=5)
    parser.add_argument("--reserve-gib", type=float, default=1,
                        help="Free disk space to retain after downloading (default: 1 GiB)")
    args = parser.parse_args()
    if args.attempts < 1:
        parser.error("--attempts must be positive")
    if not math.isfinite(args.reserve_gib) or args.reserve_gib < 0:
        parser.error("--reserve-gib must be finite and nonnegative")
    root = Path(args.output)
    if (root / "config.json").is_file():
        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        if config.get("hidden_size") != 3584 or config.get("model_type") != "qwen2_5_vl":
            raise ValueError("The output directory contains another model; choose a separate 7B directory")
    try:
        validate(root)
        print(f"Complete local 7B files found; skipping network download: {root}", flush=True)
        return
    except FileNotFoundError:
        pass
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    from huggingface_hub import HfApi, snapshot_download
    info = None
    for attempt in range(1, args.attempts + 1):
        try:
            if info is None:
                info = HfApi().model_info(MODEL, revision=args.revision, files_metadata=True)
            revision = info.sha
            preflight_space(root, info, int(args.reserve_gib * GIB))
            print(f"Downloading {MODEL}@{revision}, attempt {attempt}/{args.attempts}", flush=True)
            snapshot_download(MODEL, revision=revision, local_dir=str(root), max_workers=2,
                              allow_patterns=ALLOW_PATTERNS,
                              etag_timeout=60)
            validate(root)
        except Exception as error:
            if capacity_error(error):
                print("Disk full or quota exceeded; stopping without retries. "
                      "Existing weights, partial downloads and experiment results are preserved.", flush=True)
                raise
            if isinstance(error, ValueError):
                raise
            if attempt == args.attempts:
                raise
            print(f"{type(error).__name__}: download incomplete; keeping cached files and retrying", flush=True)
            time.sleep(min(5 * 2 ** (attempt - 1), 30))
        else:
            (root / "download_provenance.json").write_text(json.dumps(
                {"repo_id": MODEL, "resolved_revision": revision}, indent=2) + "\n", encoding="utf-8")
            print(f"7B download complete: {root}", flush=True)
            return


if __name__ == "__main__":
    main()
