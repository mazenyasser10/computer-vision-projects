#!/usr/bin/env python3
"""Fetch the ImageNet-pretrained MobileNetV3-Large weights used for transfer learning.

The file is timm's own release asset on GitHub (Apache-2.0 code; weights trained by Ross
Wightman on ImageNet-1k). Downloading it once makes training reproducible and works where the
Hugging Face hub is blocked.

    python scripts/download_backbone.py            # -> data/weights/mobilenetv3_large_100_ra-f55367f5.pth
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

URL = ("https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-weights/"
       "mobilenetv3_large_100_ra-f55367f5.pth")
SHA256 = "f55367f56f62fa6115a03033835fd60ef3094a1e0fdce6f38a5c97cbab27295f"


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/weights") / URL.rsplit("/", 1)[1]
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, out)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    if digest != SHA256:
        out.unlink()
        sys.exit(f"checksum mismatch for {out.name}: {digest}")
    print(f"ok {out}")


if __name__ == "__main__":
    main()
