"""A2: "Isda yarn?" web app. Upload or take a photo of one fish; get the top 3 species.

Run (from the isda-yarn folder):  .venv\\Scripts\\python app\\app.py   then open http://127.0.0.1:7860
"""
import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parent))

from predictor import Predictor  # noqa: E402

predictor = Predictor()


def classify(path):
    if not path:
        return {}, "Upload or take a photo first."
    result = predictor.predict(path)
    if result["status"] == "error":
        return {}, result["message"]
    return dict(result["top"]), result["message"]


with gr.Blocks(title="Isda yarn?") as demo:
    gr.Markdown("# Isda yarn?\nPhilippine freshwater fish species classifier (20 species, EfficientNetB0). "
                "Upload a photo or use your camera. One fish per photo, side view works best.")
    with gr.Row():
        photo = gr.Image(sources=["upload", "webcam"], type="filepath", label="Fish photo")
        with gr.Column():
            top3 = gr.Label(num_top_classes=3, label="Top 3 species")
            message = gr.Markdown()
    gr.Button("Identify", variant="primary").click(classify, inputs=photo, outputs=[top3, message])
    photo.change(classify, inputs=photo, outputs=[top3, message])
    gr.Markdown(f"Answers below {predictor.threshold:.0%} confidence are shown as \"not sure\". "
                "A CS333 Data Analytics project; trained on a public Kaggle dataset.")

if __name__ == "__main__":
    # show_error: a file Gradio itself cannot decode reaches the user as a message, not a silent failure
    demo.launch(server_name="127.0.0.1", server_port=7860, show_error=True)
