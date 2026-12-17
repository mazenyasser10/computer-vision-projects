"""Web demo (stretch goal): upload a tomato-leaf photo, get a diagnosis and
the bilingual farmer report (severity + what to do, English and Arabic).

    pip install gradio && python app.py        # then open http://127.0.0.1:7860

Needs the trained models in models/ (python train_classical.py && python
train_cnn.py, ideally also the cnn_mixed model, see the README). The same
file works as a Hugging Face Spaces app if models/cnn_mixed_head.pt (or
models/cnn_head.pt) and models/classical_knn.joblib are uploaded with it.
"""
import html
import os
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402

from farmer_report import default_model  # noqa: E402
from leafcls.data import read_bgr  # noqa: E402
from leafcls.report import build, to_html  # noqa: E402
from leafcls.severity import measure  # noqa: E402
from predict import Diagnoser  # noqa: E402

HERE = Path(__file__).resolve().parent
EXAMPLES = sorted(str(p) for p in (HERE / "samples").glob("*.jpg"))

d = Diagnoser(cnn_path=default_model())


def diagnose(path):
    if not path:
        raise gr.Error("Upload a photo of a tomato leaf first.")
    try:
        probs = d.cnn_probs(path)
        sev = measure(read_bgr(path))
        page = to_html(build(Path(path).name, probs, sev), sev)
    except Exception as e:  # unreadable or corrupt image
        raise gr.Error(f"Could not read that image: {e}") from e
    # The report is a full HTML page with its own styles; an iframe keeps
    # them from leaking into the Gradio UI.
    frame = (f'<iframe srcdoc="{html.escape(page)}" '
             'style="width:100%;height:1000px;border:0"></iframe>')
    return probs, d.knn_label(path), frame


demo = gr.Interface(
    fn=diagnose,
    inputs=gr.Image(type="filepath", label="Tomato leaf photo"),
    outputs=[gr.Label(num_top_classes=3, label="CNN (MobileNetV3, transfer-learned)"),
             gr.Textbox(label="Classical baseline (colour/texture + kNN)"),
             gr.HTML(label="Farmer report / تقرير المزارع")],
    examples=EXAMPLES or None,
    cache_examples=False,
    title="Tomato leaf-disease classifier",
    description="The CNN was trained on PlantVillage lab photos plus real field photos "
                "(PlantDoc) when models/cnn_mixed_head.pt exists. Accuracy on field "
                "photos is still under 50 %; see the README.",
    flagging_mode="never",
    api_name="diagnose",
)

if __name__ == "__main__":
    demo.launch(show_error=True)
