# Local F5-TTS Vietnamese WebUI

This Gradio app loads the local ViVoice checkpoint and vocabulary directly. It does not preload the default F5-TTS checkpoint.

## Install and run

Python 3.11 is recommended. The requirements file pins PyTorch 2.5.1, Torchaudio 2.5.1 and Transformers below 5 for compatibility with the F5-TTS 1.2.0 inference stack. F5-TTS supplies Gradio and the other inference dependencies.

To keep the virtual environment outside the project folder, run these commands from the project root in PowerShell:

```powershell
python3 -m venv ..\f5-tts-vi-env
..\f5-tts-vi-env\Scripts\python.exe -m pip install --upgrade pip
```

If `python3` is not available, use `py -3.11 -m venv ..\f5-tts-vi-env` instead.

For an NVIDIA GPU, install the CUDA 12.1 PyTorch wheels before the project requirements. The pinned versions prevent pip from replacing the CUDA build with a different PyTorch build. This combination also supports the GTX 1050 Ti:

```powershell
..\f5-tts-vi-env\Scripts\python.exe -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
..\f5-tts-vi-env\Scripts\python.exe -m pip install -r requirements.txt
```

For CPU-only use, skip the CUDA command and install the requirements directly:

```powershell
..\f5-tts-vi-env\Scripts\python.exe -m pip install -r requirements.txt
```

## Run

From the project root in PowerShell, start the app with:

```powershell
..\f5-tts-vi-env\Scripts\python.exe local_webui\app.py
```

Open `http://127.0.0.1:7860` if the browser does not open automatically.

Keep the `models` folder in the project root. It contains large local files and is excluded from Git.

## Download the model files

The checkpoint is about 1.35 GB, so it is intentionally downloaded separately instead of being bundled in pip or Git. From the project root in PowerShell:

```powershell
$modelDir = "models\f5-vi"
New-Item -ItemType Directory -Force -Path $modelDir | Out-Null
Invoke-WebRequest `
  -Uri "https://huggingface.co/hynt/F5-TTS-Vietnamese-ViVoice/resolve/main/model_last.pt" `
  -OutFile "$modelDir\model_last.pt"
Invoke-WebRequest `
  -Uri "https://huggingface.co/hynt/F5-TTS-Vietnamese-ViVoice/resolve/main/config.json" `
  -OutFile "$modelDir\vocal.txt"
```

The Hugging Face repository names its vocabulary `config.json`; the upstream model instructions use that file as `vocab.txt`. The app expects the same vocabulary saved locally as `vocal.txt`.

Verify the checkpoint download with its published SHA-256:

```powershell
$expected = "b57eccca05a7b9e31d672efd6796de842208574e1fef8e068794428dd9771371"
$actual = (Get-FileHash "models\f5-vi\model_last.pt" -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actual -ne $expected) { throw "Checkpoint SHA-256 mismatch: $actual" }
```

The model is licensed **CC-BY-NC-SA-4.0** for non-commercial research use. Review the [model card](https://huggingface.co/hynt/F5-TTS-Vietnamese-ViVoice) and follow its usage restrictions before using or sharing generated audio.

The app expects these local files after download:

- `models\f5-vi\model_last.pt`
- `models\f5-vi\vocal.txt`

Upload a reference voice recording, enter the exact transcript for that recording, then enter the Vietnamese text to synthesize. A transcript is required so the app does not invoke Whisper auto-transcription.

The app configures its console streams as UTF-8 so Vietnamese reference text can be logged on Windows.

## Device and memory

CUDA is used by default. The startup log prints the device used by both the transformer and vocoder. To use CPU instead:

```powershell
$env:F5_TTS_DEVICE = "cpu"
..\f5-tts-vi-env\Scripts\python.exe local_webui\app.py
```

The GTX 1050 Ti has 4 GB of VRAM and uses FP32 for this model in the installed F5-TTS loader. Keep generated text reasonably short if CUDA runs out of memory. Inference is limited to one request at a time.

The F5-TTS Vocos vocoder is loaded from the Hugging Face cache and may be downloaded on first run. The ViVoice checkpoint and vocabulary are loaded from the project folder and are excluded from Git because of their size.

The sample files in `data\` are kept in the project for local research and are tracked by Git.
