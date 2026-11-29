"""Verify the archived experiment using only the Python standard library."""
from pathlib import Path
import csv
import gzip
import hashlib
import json
import struct

ROOT = Path(__file__).resolve().parents[1]


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    manifest = json.loads((ROOT / "results/manifest.json").read_text(encoding="utf-8"))
    for relative, entry in manifest["files"].items():
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise ValueError(f"Missing or invalid manifest path: {relative}")
        if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            raise ValueError(f"Manifest mismatch: {relative}")
    datasets = {
        "train-images-idx3-ubyte": ("f68b3c2dcbeaaa9fbdd348bbdeb94873", (2051, 60000, 28, 28)),
        "train-labels-idx1-ubyte": ("d53e105ee54ea40749a09fcbcd1e9432", (2049, 60000)),
        "t10k-images-idx3-ubyte": ("9fb629c4189551a2d022fa330f9573f3", (2051, 10000, 28, 28)),
        "t10k-labels-idx1-ubyte": ("ec29112dd5afa0611ce80d1b7f02629c", (2049, 10000)),
    }
    for name, (md5, header) in datasets.items():
        raw = ROOT / "data/MNIST/raw" / name
        packed = raw.with_name(name + ".gz")
        if digest(packed, "md5") != md5:
            raise ValueError(f"MNIST MD5 mismatch: {name}")
        content = raw.read_bytes()
        if gzip.decompress(packed.read_bytes()) != content:
            raise ValueError(f"MNIST decompression mismatch: {name}")
        if struct.unpack(">" + "I" * len(header), content[:4 * len(header)]) != header:
            raise ValueError(f"MNIST IDX header mismatch: {name}")
    groups = ["B", "D", "C", "U50-before", "U50-FT", "U80-before", "U80-FT",
              "U90-before", "U90-FT", "S25-before", "S25-FT", "S50-before", "S50-FT",
              "Q-B", "Q-S25", "Q-S50"]
    for seed in [42, 2026, 3407]:
        for group in groups:
            artifact = ROOT / f"artifacts/{seed}/{group}.pt"
            run = ROOT / f"runs/{group}/{seed}"
            metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
            if digest(artifact) != metrics["checkpoint_hash"]:
                raise ValueError(f"Deployment hash mismatch: {group}/{seed}")
            with (run / "predictions.csv").open(encoding="utf-8", newline="") as stream:
                if sum(1 for _ in csv.DictReader(stream)) != 10000:
                    raise ValueError(f"Incomplete test predictions: {group}/{seed}")
    with (ROOT / "results/model_metrics.csv").open(encoding="utf-8", newline="") as stream:
        if sum(1 for _ in csv.DictReader(stream)) != 48:
            raise ValueError("Expected 48 model result rows")
    for name in ["src", "configs", "scripts", "tests", "logs", "report"]:
        if not (ROOT / name).is_dir():
            raise ValueError(f"Missing project directory: {name}")
    report_build = json.loads((ROOT / "report/evidence/build.json").read_text(encoding="utf-8"))
    if digest(ROOT / "report/main.pdf") != report_build["pdf_sha256"]:
        raise ValueError("Report PDF hash mismatch")
    for relative, expected in report_build["source_sha256"].items():
        if digest(ROOT / "report" / relative.replace("\\", "/")) != expected:
            raise ValueError(f"Report source hash mismatch: {relative}")
    print(json.dumps({"passed": True, "manifest_files": len(manifest["files"]),
                      "mnist_images": 70000, "models": 48, "predictions_per_model": 10000,
                      "report_verified": True}, indent=2))


if __name__ == "__main__":
    main()
