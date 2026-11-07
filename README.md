# Light-dial shadow guidance for anime face drawing (I665E, XIE LAB)

An iPad canvas sends a sketch to a Windows laptop; the laptop generates a cel-style anime face and shows how the
shadow falls on it for a light direction and brightness the user sets on an on-screen dial.

```
iPad Safari (canvas.html)  <--WebSocket /ws-->  FastAPI server (server.py)
                                                  |- generation: SD1.5 (SoteMix) + ControlNet scribble + LCM-LoRA + style LoRAs
                                                  |- light_shadow.py / light_service.py: head proxy -> shadow polygons
                                                  '- shadow_pipeline.py: matting (bgremove.py) + regions/face fit (decompose.py)
                                                       -> hard-edge shadow drawn on the generated picture
```

## Files
| File | Role |
| --- | --- |
| `server.py` | FastAPI app, model loading, WebSocket protocol |
| `canvas.html` | iPad page: canvas, light dial, brightness slider, previews |
| `light_shadow.py` | Head proxy, form shadow and cast shadow, polygons |
| `light_service.py` | Light message -> shadow polygons, cache, JSONL log |
| `shadow_pipeline.py` | Prepare (matting, regions, proxy fit) and render (picture with shadows, JPEG) |
| `bgremove.py` | Background removal with rembg `isnet-anime` |
| `decompose.py` | Skin and face detection, proxy fit, skin flattening, shading |

## Setup (Windows, PowerShell, in the Backend folder)
1. Create and activate a venv: `python -m venv .venv` then `.\.venv\Scripts\Activate.ps1`.
2. Install PyTorch (CUDA 12.8 build) first, then the other packages (pinned to the versions that ran on the lab laptop):
   ```powershell
   pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
   pip install -r requirements.txt
   ```
   For a different GPU or driver, take the matching command from the PyTorch website.
   `requirements.txt` has no scikit-learn on purpose: the code does not use it and it is blocked by Application Control on the lab laptop.
3. Models are **not** in this repository. Put the two LoRA files in `models\` (see the licences on their pages).
   Hugging Face downloads the rest on first start: `Disty0/SoteMix`, `latent-consistency/lcm-lora-sdv1-5`,
   `lllyasviel/control_v11p_sd15_scribble`, `stable-diffusion-v1-5`.

## Run
```powershell
.\.venv\Scripts\Activate.ps1
$env:BASE_MODEL = "Disty0/SoteMix"
$env:STYLE_LORA = "<full path>\models\Mandio.safetensors|0.6;<full path>\models\CelshadedArtStylev2.safetensors|0.3"
uvicorn server:app --host 0.0.0.0 --port 8000
```
Environment variables last only for that terminal. Open `http://<laptop-ip>:8000` on the iPad (same network).
If `BASE_MODEL` is not set the server falls back to plain SD1.5 and the style breaks.

## Status
Working on the lab laptop and iPad: generation, light dial, background removal, face fit, single-layer hard-edge shadow.
Known limits: the shadow shape comes from a generic head model (not the real nose and eyes), dark hair shows little
shadow, and the fit can be poor on some faces (`face_iou` below 0.5 in the log).

## Licences and ethics (to settle before making this public)
SoteMix, LCM-LoRA, ControlNet and the two LoRAs each have their own licences. The Mandio LoRA's training tags include
adult content and the server runs with the safety checker off (`safety_checker=None`).
