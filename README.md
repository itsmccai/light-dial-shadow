# Learning to paint shadows: light-dial shadow practice for anime faces (I665E, XIE LAB)

An iPad web page where a learner paints the shadow on an anime face for a light direction, then sees the answer.
A Python engine on a Windows laptop computes the reference shadow from the light and the face's shape. AI helps in two places:
it prepares new characters (matting, SAM 3 parts, sketch-to-character) and it explains mistakes. The engine alone decides what is correct.

Course project for I665E (AI for Drawing). The final presentation script and the deck source are in [`presentation/`](presentation/).

## What it looks like

All pictures are screenshots from the running system (iPad Safari, `/paint`).

**The page.** Canvas, part layers, light dial, brightness, tools, Rounds and Test.

![The paint page](docs/img/ui_full.jpg)

**The reference follows the dial.** Same face, two lights. The dashed outline is the engine's shadow for that light; the sun on the canvas shows where the light comes from.

| Light from the lower left | Light from the right |
| --- | --- |
| ![Light lower left](docs/img/canvas_l_a.jpg) | ![Light right](docs/img/canvas_l_b.jpg) |

**One round: light, paint, reveal.** The system gives a light, the learner paints the shadow, then the answer is drawn over the painting:
green = matched, red = missed, blue = extra. The by-part view checks face, neck and hair one at a time.

| 1. Light | 2. Paint | 3. Reveal | By part |
| --- | --- | --- | --- |
| ![Round start](docs/img/canvas_round.jpg) | ![Painting](docs/img/canvas_paint.jpg) | ![Reveal](docs/img/canvas_reveal.jpg) | ![By part](docs/img/canvas_bypart.jpg) |

**Score and explanation.** The score and the facts come from the engine. The coach (a language model) turns the facts into words.
A program checks that every number it writes is in the facts and that its verdict agrees with the score.

| Score and facts | AI coach text |
| --- | --- |
| ![Score](docs/img/panel_score.jpg) | ![Coach](docs/img/panel_coach.jpg) |

**Your own characters (practice only).** Draw a sketch and the AI colours it, or upload a picture. SAM 3 finds the parts; the shadow is an estimate.

| Sketch to character | The character with its reference | Parts found by SAM 3 |
| --- | --- | --- |
| ![Create a character](docs/img/dlg_create.jpg) | ![Generated character](docs/img/canvas_gen.jpg) | ![Parts](docs/img/dlg_parts.jpg) |

## How the shadow is computed

**Fixed reference faces (VRoid).** A head is exported once from Unity with an orthographic camera: a colour picture, part labels
(0 background, 1 face, 2 hair, 3 neck, 4 other), a 16-bit depth map used as the height map h, and a normal map.
At play time no 3D renderer runs. For a light (azimuth, elevation, intensity) the engine (`face_asset.shadow_field`, `light_shadow.py`) computes two terms per pixel at 256 x 256:

* **Form shadow:** `form = (0.62 * (1 - I) - n . L) * 40`. It is positive where the surface turns away from the light.
* **Cast shadow:** march toward the light in steps of 2 px (up to about 70 px). A pixel is blocked when the terrain at step s is higher than `h + s * tan(elevation) + 1`.

`F = max(form, cast)`; F > 0 is shadow. F is smoothed inside each part (so shadows never leak across parts), thresholded, small pieces are dropped,
and the result is cut into polygons for the face, neck and hair. Light azimuth is a screen angle (0 = right, 90 = down).

| Height | Normal | Parts | Form | Cast | Merged | Polygons |
| --- | --- | --- | --- | --- | --- | --- |
| ![Height](docs/img/v_height.jpg) | ![Normal](docs/img/v_normal.jpg) | ![Parts](docs/img/v_labels.jpg) | ![Form](docs/img/v_form.jpg) | ![Cast](docs/img/v_cast.jpg) | ![Merged](docs/img/v_final.jpg) | ![Polygons](docs/img/v_polys.jpg) |

**Uploaded or generated pictures.** There is no 3D model, so the height map is estimated (`upload_router.py`, about 20 to 60 s, once per face):
normalise to 512 x 512, cut out the foreground (the file's alpha, else rembg), find face / neck / hair with SAM 3 (`annotate_sam3.py`),
then build a dome: height rises from the outline toward the centre like half an ellipsoid (face 115, head shell 150, hair on top of it,
neck low, a small bump at the SAM 3 nose). Normals come from the height gradient. The same engine then runs. It is an estimate, so these faces are for practice and are never scored.

| Picture | Cut out | Parts | Dome height | Estimated shadow |
| --- | --- | --- | --- | --- |
| ![Input](docs/img/g_in.jpg) | ![Cut out](docs/img/g_cut.jpg) | ![Parts](docs/img/g_parts.jpg) | ![Dome](docs/img/g_dome.jpg) | ![Shadow](docs/img/g_final.jpg) |

## Evaluation (offline)

Engine against real shadows ray-cast in Unity (`eval_gt.py`, `eval_upload.py`): tolerance 6 px, mean over 8 azimuths, intensity 0.7, two VRoid faces.

| Route | Face F1 | Neck F1 | Precision | Recall |
| --- | --- | --- | --- | --- |
| 3D (real depth and normals) | 0.78 to 0.79 | 0.98 to 0.99 | 0.96 | 0.70 to 0.73 |
| Upload (estimated dome) | 0.64 to 0.70 | 0.65 to 0.66 | 0.60 to 0.67 | 0.76 to 0.83 |

The upload route depends strongly on the light (per-light F1 from 0.43 to 0.85 at elevation 20 degrees), so it is not scored.
At elevation 55 degrees every route is about 0.5.

AI coach stress test (`coach_eval.py`, 1000 synthetic cases, judge model separate from the coach; results in `coach_eval/`):
the program check fired on 1 of 1000 first answers and no answer was thrown away after the retry; the judge still found 2.2% of sentences (121 of 5401)
not backed by the engine facts, and 11.6% of answers had at least one. The check is a safety net, not a guarantee.

User study: designed (group A: score, overlay and answer; group B: A plus light arrow, reason, part view and retry; then an unaided Test on three unseen lights
on the fixed face, `?study=1`). **There are no participant results yet.**

## Files

| File | Role |
| --- | --- |
| `server.py` | FastAPI app, WebSocket protocol, `/paint` page, routers |
| `paint.html` | iPad page: canvas, layers, light dial, Rounds, Test, coach panel |
| `light_shadow.py`, `face_asset.py` | Form and cast shadow, per-part smoothing, polygons, dome height maps |
| `face_maps.py`, `fixed_face.py`, `layers.py` | Fixed reference faces (Unity maps), per-face cache, teaching layers |
| `workspace.py` | Painting workspace and saving each attempt |
| `upload_router.py`, `annotate_sam3.py`, `bgremove.py` | Upload route: normalise, rembg, SAM 3 parts |
| `gen_router.py` | Sketch to character (SD 1.5 anime base + ControlNet scribble + LCM-LoRA) |
| `coach.py` | AI coach with the grounding check |
| `eval_gt.py`, `eval_upload.py`, `coach_eval.py`, `score_saves.py`, `check_maps.py` | Offline evaluation and map checks |

## Setup (Windows, PowerShell, in the Backend folder)

1. Create and activate a venv: `python -m venv .venv`, then `.\.venv\Scripts\Activate.ps1`.
2. Install PyTorch (CUDA 12.8 build) first, then the other packages:
   ```powershell
   pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
   pip install -r requirements.txt
   ```
   For a different GPU or driver, take the matching command from the PyTorch website.
3. Models are **not** in this repository. Put the two LoRA files in `models\`. Hugging Face downloads the rest on first start.
4. SAM 3 usually lives in its own conda environment; point `SAM3_PYTHON` at that python.

## Run

```powershell
.\.venv\Scripts\Activate.ps1
$env:ANTHROPIC_API_KEY = "<your key>"      # the coach; only ever set it in the terminal, never commit it
$env:BASE_MODEL = "Disty0/SoteMix"
$env:STYLE_LORA = "<full path>\models\Mandio.safetensors|0.6;<full path>\models\CelshadedArtStylev2.safetensors|0.3"
$env:SAM3_PYTHON = "<path to the SAM 3 python.exe>"
uvicorn server:app --host 0.0.0.0 --port 8000
```

Environment variables last only for that terminal. On the iPad (same network) open `http://<laptop-ip>:8000/paint`.
For the user study open `/paint?study=1`: uploads and the coach's pick are switched off so everyone uses the fixed reference face.
If `BASE_MODEL` is not set the server falls back to plain SD 1.5 and the style breaks.

## Known limits

* The 3D route misses about a third of the real shadow (recall 0.70 to 0.73); measured on two VRoid faces only.
* Uploaded and generated faces get an estimated shadow (no nose or cheek relief, hair is a rough block); practice only.
* The coach can still write sentences the facts do not support, and it was tested on synthetic cases, not learners.
* No participant results yet; group B bundles several features, so a difference would not show which one helps.

## Licences and ethics (to settle before making this public)

SoteMix, LCM-LoRA, ControlNet and the two LoRAs each have their own licences. The Mandio LoRA's training tags include
adult content and the server runs with the safety checker off (`safety_checker=None`).
Saved attempts and uploaded faces (`saves/`, `faces/my_*`) are participants' data and are not meant to be published.
