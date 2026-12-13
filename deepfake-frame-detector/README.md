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

Status: **trained and evaluated on OpenForensics** (open, CC BY 4.0) on a 4-core CPU:
**98.4% accuracy, 0.999 AUC** on 5,263 held-out test faces. FaceForensics++ is fully supported
but needs an access request, so it has not been run yet. See [Results](#results).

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

EfficientNet-B0 (ImageNet weights), 224 px crops, 4 epochs (1 with the backbone frozen), batch 32,
trained on a 4-core CPU in about 40 minutes. Data: a subset of OpenForensics.

| Split | OpenForensics source | Images | Face crops (real / fake) |
|---|---|---|---|
| train | `Train_part_5.zip` | 4,356 | 7,956 / 6,077 |
| val | `Val.zip` (random 1,200 images) | 1,200 | 758 / 1,719 |
| test | `Test-Dev_part_2.zip` (random 2,000 images) | 2,000 | 2,229 / 3,034 |

The test images come from OpenForensics' separate Test-Dev set and were never seen in training
or model selection.

| Test set | Faces | Accuracy | AUC | Confusion (rows real, fake) |
|---|---|---|---|---|
| OpenForensics Test-Dev, as released | 5,263 | **98.4%** | **0.999** | [[2168, 61], [22, 3012]] |
| Same faces, downscaled ×0.5 + JPEG quality 40 | 5,263 | 70.5% | 0.946 | [[2211, 18], [1536, 1498]] |

Validation AUC by epoch: 0.883 (head only), 0.995, 0.997, 0.997.

![ROC on the OpenForensics test set](docs/roc_openforensics_test.png)

What the numbers say:

- **In-distribution it is nearly perfect.** OpenForensics fakes come from one family of GAN
  face-synthesis methods, and a fine-tuned CNN picks up their fingerprint easily.
- **Compression breaks the threshold, not the ranking.** After downscaling and heavy JPEG, AUC is
  still 0.946, but half of the fakes fall below 0.5 and are called real. The compression wipes the
  high-frequency traces the model relies on. Re-picking the threshold on compressed validation
  data, or training with stronger compression augmentation, would recover much of this.
- **Image "video" scores:** OpenForensics is still images, so the video-level vote in
  `evaluate.py` groups the faces of one image with the same label (3,328 groups, 98.5% vote
  accuracy). It only means something on real video data such as FF++.
- **Not yet measured:** cross-dataset transfer (OpenForensics → FF++ or Celeb-DF), which is
  where published detectors drop the most. This is the next experiment once FF++ access arrives.

### Where the model looks (Grad-CAM)

![Grad-CAM on test faces](docs/gradcam_examples.png)

Top row: random test faces (4 real, 4 fake) with the fake probability. Bottom row: Grad-CAM for
the "fake" output. On fakes the evidence sits in the inner face (eyes, nose, mouth), which is the
region the GAN re-synthesised, rather than in the hair or background. On real faces the map is weak
and scattered; it is normalised per image, so the hot spots there carry little meaning. Images:
OpenForensics, CC BY 4.0 (Le et al., 2021).

### Reproduce

```bash
mkdir -p datasets/OpenForensics   # about 9 GB; unzip the three .zip files there afterwards
for f in Train_poly.json Train_part_5.zip Val_poly.json Val.zip Test-Dev_poly.json Test-Dev_part_2.zip; do
  wget -O datasets/OpenForensics/$f "https://zenodo.org/records/5528418/files/$f?download=1"
done
python scripts/prepare_data.py openforensics --root datasets/OpenForensics --out data/openforensics
python train.py --manifest data/openforensics/manifest.csv --out runs/of_b0 --epochs 4 --warmup 1
python evaluate.py --ckpt runs/of_b0/best.pt --manifest data/openforensics/manifest.csv --split test
python scripts/gradcam_panel.py --ckpt runs/of_b0/best.pt --manifest data/openforensics/manifest.csv --out docs/gradcam_examples.png
```

The run above capped Val at 1,200 and Test-Dev at 2,000 images (`--max-images`, run per split);
with everything above the numbers will differ slightly.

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
`--max-images` to cap each split. The exact subset used for the results is listed in
[Reproduce](#reproduce).

The `*_poly.json` files are COCO-style with categories `Real` (0) and `Fake` (1), and the
script only uses images that are actually on disk, so you can download just some parts.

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

> Not yet run end to end: from the cloud machine used for training, Wikimedia answered every
> request with "429 Too Many Requests", so `fetch_samples.py` is covered only by a unit test with a
> mocked API response. Run it from your own connection. It backs off when rate-limited, and
> Wikimedia asks API clients to identify themselves, so pass `--contact <your URL or e-mail>`.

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

- Trained and tested on one dataset only. Expect a large drop on other generators (FF++,
  Celeb-DF, modern diffusion face swaps) until it is trained on them.
- Sensitive to heavy compression (see the second results row). Next: stronger JPEG/resize
  augmentation and a threshold tuned on compressed validation data.
- Trained on about 10% of OpenForensics' training set for 4 epochs on CPU. More data and a GPU
  run with EfficientNet-B4 are the cheapest gains.
- The video-level vote is untested on real video until FF++ or Celeb-DF is available.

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
│   ├── fetch_samples.py Wikimedia Commons photos + classical swaps, with SOURCES.csv
│   └── gradcam_panel.py Grad-CAM figure of random test faces
├── docs/                result figures (ROC, Grad-CAM)
├── train.py  evaluate.py  predict.py
└── tests/test_pipeline.py   offline smoke tests on synthetic data
```

## References

- Rössler et al., *FaceForensics++: Learning to Detect Manipulated Facial Images*, ICCV 2019.
- Le et al., *OpenForensics: Large-Scale Challenging Dataset for Multi-Face Forgery Detection and Segmentation In-The-Wild*, ICCV 2021.
- Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017.
- Tan & Le, *EfficientNet*, ICML 2019.
- Wu et al., YuNet face detector, OpenCV model zoo.
