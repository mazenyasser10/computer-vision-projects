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
| [crowd-density-estimator](crowd-density-estimator/) | Hajj/Umrah crowd density: classical edge/texture baseline and a lightweight CNN density regressor, heat-map with safe / caution / overcrowded levels, and a rate-of-increase warning for video |

## Conventions

- One folder per project, named in `kebab-case`.
- Each project has its own `README.md` and `requirements.txt`.
- Large datasets, model weights and outputs are not committed (see `.gitignore`).
