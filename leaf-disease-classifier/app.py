"""Web demo (stretch goal): upload a tomato-leaf photo, get a diagnosis.

    pip install gradio && python app.py

The same file can be used as a Hugging Face Spaces app once
models/cnn_head.pt and models/classical_knn.joblib are uploaded with it.
"""
import gradio as gr

from predict import Diagnoser

d = Diagnoser()


def diagnose(path):
    return d.cnn_probs(path), d.knn_label(path)


demo = gr.Interface(
    fn=diagnose,
    inputs=gr.Image(type="filepath", label="Tomato leaf photo"),
    outputs=[gr.Label(num_top_classes=3, label="CNN (MobileNetV3, transfer-learned)"),
             gr.Textbox(label="Classical baseline (colour/texture + kNN)")],
    title="Tomato leaf-disease classifier",
    description="Trained on PlantVillage lab photos: expect much lower accuracy on "
                "cluttered field photos (see README).",
)

if __name__ == "__main__":
    demo.launch()
