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
| [document-scanner](document-scanner/) | Project 1: phone photo of a page or ID card → flat, clean scan (Canny/Hough corners, homography, adaptive threshold) and batch export to a searchable PDF |

## Conventions

- One folder per project, named in `kebab-case`.
- Each project has its own `README.md` and `requirements.txt`.
- Large datasets, model weights and outputs are not committed (see `.gitignore`).
