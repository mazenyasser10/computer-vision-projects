"""Download the real handwriting samples used in the demo (not committed to git).

All three are scans of a handwriting exercise by Wikimedia Commons user "Inselleben"
(2005), dual-licensed GFDL 1.2+ / CC BY-SA 3.0. If you publish the demo outputs,
credit the author and keep the same licence (share-alike).
"""
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "samples"

SAMPLES = {
    # name: (direct file URL, description page)
    "ba-ya.png": ("https://upload.wikimedia.org/wikipedia/commons/9/9e/Arabic_alphabet_ba-ya.png",
                  "https://commons.wikimedia.org/wiki/File:Arabic_alphabet_ba-ya.png"),
    "ra-zay.png": ("https://upload.wikimedia.org/wikipedia/commons/7/74/Arabic_alphabet_ra-zay.png",
                   "https://commons.wikimedia.org/wiki/File:Arabic_alphabet_ra-zay.png"),
    "alif.png": ("https://upload.wikimedia.org/wikipedia/commons/9/90/Arabic_alphabet_alif.png",
                 "https://commons.wikimedia.org/wiki/File:Arabic_alphabet_alif.png"),
}

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, (url, page) in SAMPLES.items():
        dest = OUT / name
        if dest.exists():
            print("exists:", dest)
            continue
        # Wikimedia asks automated clients to send a descriptive User-Agent.
        req = urllib.request.Request(url, headers={"User-Agent": "cse381-arabic-ocr-demo/1.0 (student project)"})
        with urllib.request.urlopen(req) as r:
            dest.write_bytes(r.read())
        print("saved", dest, "<-", page)
