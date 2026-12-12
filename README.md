# Computer Vision Projects

A collection of computer vision projects. Each project lives in its own subfolder with its own code, notes and dependencies.

## Layout

```
computer-vision-projects/
├── <project-name>/
│   ├── README.md          # what the project does and how to run it
│   ├── requirements.txt   # project-specific Python dependencies
│   └── ...
└── ...
```

## Projects

| Project | Description |
|---------|-------------|
| [panorama-stitcher](panorama-stitcher/) | Project 3: N-image landmark/campus panorama stitching (SIFT/ORB, RANSAC homography, multi-band blending, automatic image ordering) |

## Conventions

- One folder per project, named in `kebab-case`.
- Each project has its own `README.md` and `requirements.txt`.
- Large datasets, model weights and outputs are not committed (see `.gitignore`).
