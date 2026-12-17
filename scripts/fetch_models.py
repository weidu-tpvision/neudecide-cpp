#!/usr/bin/env python3
"""Download NeuDecide model artifacts from Hugging Face Hub using only Python stdlib."""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_REPO = "neuphonic/neudecide"
DEFAULT_VARIANT = "q4"


def download_file(repo: str, filename: str, dest: Path, revision: str = "main", token: str | None = None) -> None:
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {filename} (already exists, {dest.stat().st_size:,} bytes)")
        return

    req = urllib.request.Request(url)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    req.add_header("User-Agent", "neudecide-cpp/0.1")

    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[get ] {url} -> {dest}")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
            total = int(resp.headers.get("Content-Length", "0") or 0)
            read = 0
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                read += len(chunk)
            print(f"[done] {filename} ({read:,} bytes" + (f" / {total:,}" if total else "") + ")")
        tmp.replace(dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch NeuDecide ONNX model files from Hugging Face Hub")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="Hugging Face repo id")
    parser.add_argument("--variant", default=DEFAULT_VARIANT, help="Model variant from config.json (e.g. q4, fp32)")
    parser.add_argument("--revision", default="main", help="Git revision / branch")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "models" / "neudecide",
        help="Destination directory",
    )
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"), help="Optional HF token")
    args = parser.parse_args()

    token = args.token
    if not token:
        tok_file = Path.home() / ".cache" / "huggingface" / "token"
        if tok_file.exists():
            token = tok_file.read_text(encoding="utf-8").strip() or None

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    config_path = out_dir / "config.json"
    download_file(args.repo, "config.json", config_path, args.revision, token)
    config = json.loads(config_path.read_text(encoding="utf-8"))

    # Tokenizer: prefer tokenizer.json (our pure-C++ BPE loader reads it directly), fallback to tokenizer.model
    tok_downloaded = False
    for tok_name in ("tokenizer.json", "tokenizer.model"):
        try:
            download_file(args.repo, tok_name, out_dir / tok_name, args.revision, token)
            tok_downloaded = True
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                continue
            raise
    if not tok_downloaded:
        print("Error: neither tokenizer.json nor tokenizer.model found in repo", file=sys.stderr)
        return 1

    variants = config.get("variants") or {"fp32": {"graphs": config["graphs"]}}
    if args.variant not in variants:
        print(f"Error: variant {args.variant!r} not in {sorted(variants)}", file=sys.stderr)
        return 1

    graphs = variants[args.variant]["graphs"]
    for key, rel_path in graphs.items():
        download_file(args.repo, rel_path, out_dir / rel_path, args.revision, token)

    print(f"\nModel ready in {out_dir}")
    print(f"Available variants in config.json: {sorted(variants)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
