"""Web demo (stretch goal): upload a tomato-leaf photo, get a diagnosis.

    pip install gradio && python app.py        # then open http://127.0.0.1:7860

Needs the trained models in models/ (python train_classical.py && python
train_cnn.py). The same file works as a Hugging Face Spaces app if
models/cnn_head.pt and models/classical_knn.joblib are uploaded with it.
"""
import os
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402

from predict import Diagnoser  # noqa: E402

HERE = Path(__file__).resolve().parent
EXAMPLES = sorted(str(p) for p in (HERE / "samples").glob("*.jpg"))

d = Diagnoser()


def diagnose(path):
    if not path:
        raise gr.Error("Upload a photo of a tomato leaf first.")
    try:
        return d.cnn_probs(path), d.knn_label(path)
    except Exception as e:  # unreadable or corrupt image
        raise gr.Error(f"Could not read that image: {e}") from e


demo = gr.Interface(
    fn=diagnose,
    inputs=gr.Image(type="filepath", label="Tomato leaf photo"),
    outputs=[gr.Label(num_top_classes=3, label="CNN (MobileNetV3, transfer-learned)"),
             gr.Textbox(label="Classical baseline (colour/texture + kNN)")],
    examples=EXAMPLES or None,
    cache_examples=False,
    title="Tomato leaf-disease classifier",
    description="Trained on PlantVillage lab photos (one leaf, plain background). "
                "Expect much lower accuracy on cluttered field photos; see the README.",
    flagging_mode="never",
    api_name="diagnose",
)

if __name__ == "__main__":
    demo.launch(show_error=True)
