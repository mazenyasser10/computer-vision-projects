# Deepfake / Face-Swap Frame Detector

CSE381 capstone, catalog project 15. Given a video (or a single frame) with a face in it,
decide whether the face is **real or manipulated** (deepfake, face swap, face reenactment).

```
video ─► sample N frames ─► detect + crop largest face ─► CNN (ImageNet → fine-tuned) ─► P(fake) per frame
                                (YuNet or Haar, 30% margin)      EfficientNet-B0 default            │
                                                                                                    ▼
                                                     video verdict = majority vote over frames (ties → mean prob)
                                                     + Grad-CAM / occlusion maps: where is the evidence?
```

Status: **first version**. The code runs end to end and is covered by offline smoke tests on
synthetic data. It has **not yet been trained on a real deepfake dataset**; the results table
below is empty until that happens.

## Pipeline

- **Face crop margin 30%.** Face-swap artefacts sit at the blend boundary, so the crop keeps hair
  and jawline. Guess: worth an ablation (0.1 / 0.3 / 0.5).
- **YuNet by default, Haar as fallback.** YuNet (OpenCV model zoo) is far more robust on
  profile faces; its ONNX file is downloaded once to `~/.cache/dfd/`. If the download fails it
  falls back to the bundled Haar cascade. OpenCV 5 moved Haar cascades into the contrib package,
  which is why `requirements.txt` installs `opencv-contrib-python-headless`.
- **EfficientNet-B0** default (`--backbone` also takes efficientnet_b4, resnet18/50, convnext_tiny).
  EfficientNets are the usual strong baseline in the DFDC and FF++ literature. One warm-up epoch
  trains only the head, then everything is fine-tuned with a lower backbone learning rate.
- **Augmentation includes random JPEG re-compression and blur**, since real-world clips are
  re-encoded and detectors trained on pristine frames collapse on them.
- **Class balance** via a weighted sampler rather than loss weights.
- **Video verdict = majority vote** as the brief asks; the mean probability is reported too
  (usually a slightly better ranking score).
- Best checkpoint is chosen by validation frame AUC.

## Results

| Train → test | Backbone | Frame AUC | Video acc (vote) | Notes |
|---|---|---|---|---|
| _not run yet_ | | | | |

Things worth reporting once trained: per-method AUC on FF++, c23 vs c40, OpenForensics → FF++
cross-dataset AUC, and a few Grad-CAM panels.

## How to run

```bash
cd deepfake-frame-detector
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests          # ~30 s on CPU, no downloads
```

### 1. First run on an open dataset (OpenForensics, CC BY 4.0)

FaceForensics++ needs an access request (see below), so the first run uses
[OpenForensics](https://zenodo.org/records/5528418): open on Zenodo, **CC BY 4.0**, 115k images
with per-face boxes labelled Real / Fake. Its smallest part is enough to start:

```bash
mkdir -p datasets/OpenForensics && cd datasets/OpenForensics
wget https://zenodo.org/records/5528418/files/Val.zip https://zenodo.org/records/5528418/files/Val_poly.json  # 3.2 GB
unzip Val.zip && cd ../..
python scripts/prepare_data.py openforensics --root datasets/OpenForensics --out data/openforensics
```

With only `Val` downloaded every crop lands in the `val` split. For a real experiment also
fetch `Train_part_*.zip` + `Train_poly.json` and `Test-Dev_*` (about 37 GB more), or use
`--max-images` to cap each split.

> **Guess to check:** I assumed `*_poly.json` is COCO-style with categories named "Real" and
> "Fake" (that's what the paper describes). Run `head -c 2000 datasets/OpenForensics/Val_poly.json`
> after downloading; if the names differ, adjust `category_to_label` in `scripts/prepare_data.py`.

Caveat: OpenForensics fakes are still images made with GAN face synthesis, not video face
swaps, so a model trained only on it will transfer imperfectly to FF++-style videos. That is
a fine first experiment to report (cross-dataset generalisation is the open problem in this field).

### 2. FaceForensics++ (the target dataset)

1. Fill in the access form linked from the [FaceForensics GitHub](https://github.com/ondyari/FaceForensics)
   and accept the [Terms of Use](https://kaldir.vc.in.tum.de/faceforensics_tos.pdf). You receive a download script.
2. Download, for example, the c23 (light compression) videos:
   `python download-FaceForensics.py datasets/FF++ -d all -c c23 -t videos`
3. Extract crops using the official train/val/test splits (fetched from the FF++ repo automatically):

```bash
python scripts/prepare_data.py ff++ --root datasets/FF++ --out data/ffpp_c23 --compression c23 --frames 32 --balance
python train.py    --manifest data/ffpp_c23/manifest.csv --out runs/ffpp_b0 --epochs 10
python evaluate.py --ckpt runs/ffpp_b0/best.pt --manifest data/ffpp_c23/manifest.csv --split test
```

`--balance` samples fewer frames from each fake video so real and fake crops are about equal
(FF++ has four fakes per real video). `evaluate.py` reports frame and video accuracy/AUC overall
and **per manipulation method** (Deepfakes, Face2Face, FaceSwap, NeuralTextures).

### 3. Any other video dataset

Put videos into `real/` and `fake/` folders (Celeb-DF v2, a DFDC subset, your own clips) and run
`prepare_data.py videos --root <folder> --out data/<name>`. The split is per video and stratified
by class. If real and fake videos share identities, split by identity instead (see the note in the script).

### 4. Inference and explanations

```bash
python predict.py --ckpt runs/ffpp_b0/best.pt --input clip.mp4 --frames 32 --save-vis out/clip
python predict.py --ckpt runs/ffpp_b0/best.pt --input clip.mp4 --explain gradcam   --save-vis out/clip_cam
python predict.py --ckpt runs/ffpp_b0/best.pt --input face.jpg --explain occlusion --save-vis out/face_occ
```

Prints the verdict, the fraction of frames voted fake and the mean fake probability, and saves
each face crop with its score (and heat-map) plus `result.json`. The Grad-CAM and occlusion maps
are the brief's stretch goal: they show whether the model looks at blending boundaries, mouth and
eyes (good) or at background and hair (a sign it learned a dataset shortcut).

### 5. Sample pictures from the internet

```bash
python scripts/fetch_samples.py --out data/samples --count 24
python evaluate.py --ckpt runs/ffpp_b0/best.pt --manifest data/samples/manifest.csv --split test --out runs/ffpp_b0/eval_samples
```

This searches **Wikimedia Commons** for portrait photos, keeps only files licensed public domain,
CC0, CC BY or CC BY-SA with exactly one clear face, and writes `SOURCES.csv` with the page, author
and licence of every photo. It then makes a "fake" version of each by pasting another sampled
person's face onto it with a classical landmark-aligned, colour-matched Poisson blend
(`dfd/swap.py`). That gives a small, clearly licensed demo and an out-of-domain sanity check.
The swaps are crude compared with modern deepfakes, so treat a good score on them as a floor,
not a result. Nothing is downloaded into git: everything lands in `data/` (ignored).

> Untested here: Wikimedia was not reachable when this was built, so `fetch_samples.py` is
> covered only by a unit test with a mocked API response. Wikimedia asks API clients to identify
> themselves; pass `--contact <your URL or e-mail>`.

## Data and licences

Check access terms before you download, and **never commit dataset files, crops or weights**
(the repo `.gitignore` already excludes `data/`, `datasets/`, `runs/` and `*.pt`).

| Dataset | Content | Access | Licence / terms |
|---|---|---|---|
| [OpenForensics](https://zenodo.org/records/5528418) (Le et al., ICCV 2021) | 115k images, multi-face, per-face real/fake boxes and masks | Open download, 56 GB total, Val part 3.2 GB | CC BY 4.0: cite the paper |
| [FaceForensics++](https://github.com/ondyari/FaceForensics) (Rössler et al., ICCV 2019) | 1,000 YouTube videos × 4–5 manipulation methods, raw/c23/c40 | Request form, then download script | [Terms of Use](https://kaldir.vc.in.tum.de/faceforensics_tos.pdf): research use, no redistribution. The splits JSON and code are MIT |
| Celeb-DF v2 | 590 real, 5,639 face-swap celebrity videos | Request form | Research use; see the authors' terms |
| DFDC (Meta, Kaggle) | ~100k clips, many swap methods | Kaggle account + competition rules | See the dataset's own terms |
| [DeepSpeak v1](https://huggingface.co/datasets/faridlab/deepspeak_v1) | 44 h of webcam videos, lip-sync + face-swap | Gated on Hugging Face | Free for academic use after request |
| Wikimedia Commons samples (`fetch_samples.py`) | Portrait photos + our classical swaps | Open | Per file, recorded in `SOURCES.csv`; keep attribution, share CC BY-SA derivatives alike |

The ImageNet backbone weights come from torchvision (BSD-3 code; the weights were trained on
ImageNet, which is for non-commercial research).

## What to capture yourself

The brief uses public datasets only, so nothing has to be captured. Two optional additions make the demo stronger:

- **Real clips:** a few 10–20 s webcam or phone clips of consenting team members, to check the false-positive rate on footage the model has never seen (put them in a `real/` folder, see "Any other video dataset" above).
- **Fake clips:** only face swaps made **of team members, with their consent**, using an open-source tool, to test cross-method generalisation. Never use other people's faces.

## Limitations and next steps

### Responsible use

A detector like this gives a probability, not proof. It is easy to fool with a new generation
method or heavy compression, and it can be wrong about real people. Do not use its output alone
to accuse anyone of faking media, and do not run it on private footage of people without consent.

## Project layout

```
deepfake-frame-detector/
├── dfd/                 package: faces.py (detect/crop), video.py, manifest.py, data.py,
│                        model.py, metrics.py, infer.py, explain.py (Grad-CAM, occlusion), swap.py
├── scripts/
│   ├── prepare_data.py  raw dataset → face crops + manifest.csv (ff++ / videos / openforensics)
│   └── fetch_samples.py Wikimedia Commons photos + classical swaps, with SOURCES.csv
├── train.py  evaluate.py  predict.py
└── tests/test_pipeline.py   offline smoke tests on synthetic data
```

## References

- Rössler et al., *FaceForensics++: Learning to Detect Manipulated Facial Images*, ICCV 2019.
- Le et al., *OpenForensics: Large-Scale Challenging Dataset for Multi-Face Forgery Detection and Segmentation In-The-Wild*, ICCV 2021.
- Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017.
- Tan & Le, *EfficientNet*, ICML 2019.
- Wu et al., YuNet face detector, OpenCV model zoo.
