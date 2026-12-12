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
| [ar-exhibit-guide](ar-exhibit-guide/) | Project 12: marker-based AR guide for museum and campus exhibits. ArUco and image-target detection, solvePnP pose, and info cards anchored to the marker, tested on real OpenCV sample photos and on synthetic footage with ground truth. |

## Conventions

- One folder per project, named in `kebab-case`.
- Each project has its own `README.md` and `requirements.txt`.
- Large datasets, model weights and outputs are not committed (see `.gitignore`).
