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
| [parking-occupancy-counter](parking-occupancy-counter/) | Catalog #7: count free/occupied parking bays from one fixed camera (edge density, MOG2, empty-lot difference, temporal smoothing) and chart occupancy over a day. 93% bay accuracy on held-out real PKLot photos. |

## Conventions

- One folder per project, named in `kebab-case`.
- Each project has its own `README.md` and `requirements.txt`.
- Large datasets, model weights and outputs are not committed (see `.gitignore`).
