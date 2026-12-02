import os
import sys
from pathlib import Path

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

import gradio as gr
import torch
from f5_tts.api import F5TTS


ROOT_DIR = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = ROOT_DIR / "models" / "f5-vi" / "model_last.pt"
VOCAB_PATH = ROOT_DIR / "models" / "f5-vi" / "vocal.txt"
DEVICE = os.environ.get("F5_TTS_DEVICE", "cuda").strip()
PORT = int(os.environ.get("F5_TTS_PORT", "7860"))

if not CHECKPOINT_PATH.is_file():
    raise FileNotFoundError(f"Local checkpoint not found: {CHECKPOINT_PATH}")
if not VOCAB_PATH.is_file():
    raise FileNotFoundError(f"Local vocabulary not found: {VOCAB_PATH}")
if DEVICE.startswith("cuda") and not torch.cuda.is_available():
    raise RuntimeError("CUDA was requested but is not available in this Python environment.")

print(f"Loading local F5-TTS checkpoint on {DEVICE}: {CHECKPOINT_PATH}")
tts = F5TTS(
    model="F5TTS_v1_Base",
    ckpt_file=str(CHECKPOINT_PATH),
    vocab_file=str(VOCAB_PATH),
    device=DEVICE,
)
print(
    "Loaded transformer on "
    f"{next(tts.ema_model.parameters()).device}; "
    f"vocoder on {next(tts.vocoder.parameters()).device}"
)


def generate_speech(
    reference_audio: str | None,
    reference_text: str,
    target_text: str,
    inference_steps: int,
    speed: float,
) -> tuple[int, object]:
    if not reference_audio:
        raise gr.Error("Upload a reference voice recording.")
    if not reference_text or not reference_text.strip():
        raise gr.Error("Enter the exact transcript spoken in the reference audio.")
    if not target_text or not target_text.strip():
        raise gr.Error("Enter the text to synthesize.")

    audio, sample_rate, _ = tts.infer(
        ref_file=reference_audio,
        ref_text=reference_text.strip(),
        gen_text=target_text.strip(),
        nfe_step=int(inference_steps),
        speed=float(speed),
        show_info=gr.Info,
    )
    if audio is None:
        raise gr.Error("F5-TTS did not return generated audio.")
    return sample_rate, audio


with gr.Blocks(title="F5-TTS Vietnamese Voice") as app:
    gr.Markdown(
        f"""# F5-TTS Vietnamese Voice
Local checkpoint: `{CHECKPOINT_PATH}`

Device: **{DEVICE}**. Enter the transcript for the reference recording; automatic transcription is not used.
"""
    )

    with gr.Row():
        with gr.Column():
            reference_audio = gr.Audio(
                label="Reference voice",
                type="filepath",
                sources=["upload", "microphone"],
            )
            reference_text = gr.Textbox(
                label="Reference transcript",
                lines=3,
                placeholder="The exact words spoken in the reference recording",
            )
        with gr.Column():
            target_text = gr.Textbox(
                label="Text to synthesize",
                lines=6,
                placeholder="Enter Vietnamese text",
            )
            inference_steps = gr.Slider(
                label="Inference steps",
                minimum=8,
                maximum=48,
                value=32,
                step=1,
            )
            speed = gr.Slider(
                label="Speech speed",
                minimum=0.75,
                maximum=1.25,
                value=1.0,
                step=0.05,
            )

    generate_button = gr.Button("Generate speech", variant="primary")
    generated_audio = gr.Audio(label="Generated speech")
    generate_button.click(
        generate_speech,
        inputs=[reference_audio, reference_text, target_text, inference_steps, speed],
        outputs=generated_audio,
        concurrency_limit=1,
    )


if __name__ == "__main__":
    app.queue().launch(
        server_name="127.0.0.1",
        server_port=PORT,
        inbrowser=True,
    )
