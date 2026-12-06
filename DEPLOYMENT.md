# Vercel frontend + Render backend

This configuration uses **free hosting only**: Vercel static hosting and a
Render Free web service. Deployment requires access to your GitHub, Vercel and
Render accounts. Do not upgrade or add paid compute.

The browser downloads the interface from Vercel and sends images **directly to
Render over HTTPS**. Flask and YOLO run on Render. Vercel does not run Python or
proxy the image through a Function. No database is required.

## 1. GitHub source repository

The project repository is:

https://github.com/AmbadkarAniket/ai-object-detection-system

It was created private. Sign in to the owning GitHub account to view it. Connect
that same repository to Vercel and Render. Source images, personal uploads,
datasets, Python environments and training checkpoints are excluded. The
pretrained ONNX export is included for free-server inference.

To clone the project locally:

```bat
git clone https://github.com/AmbadkarAniket/ai-object-detection-system.git
cd ai-object-detection-system
```

## 2. Create the Vercel frontend

In Vercel, add a project and import the repository:

| Setting | Value |
|---|---|
| Root Directory | `frontend` |
| Framework Preset | Other |
| Build Command | Leave empty |
| Install Command | Leave empty |
| Output Directory | `.` |

`frontend/vercel.json` supplies these static-site settings. No Node framework
or JavaScript build is required. Deploy and copy the production URL, for
example `https://your-object-detector.vercel.app`.

At this stage, the page opens but reports that the analysis service is
unavailable, because the backend URL has not been set yet. This is expected.
See [Vercel configuration](https://vercel.com/docs/project-configuration/vercel-json).

## 3. Create the Render backend

In Render, choose **New → Blueprint** and connect the same repository. Render
reads `render.yaml` and builds the Docker image. Check the service settings
before creating it:

| Setting | Value |
|---|---|
| Runtime | Docker |
| Repository root | Folder containing `Dockerfile` and `app.py` |
| Dockerfile | `./Dockerfile` |
| Health Check Path | `/health` |
| `HOSTED` environment variable | `1` |
| `INFERENCE_RUNTIME` | `onnx` |
| `MAX_DECODE_PIXELS` | `12000000` |
| `ALLOWED_ORIGINS` environment variable | Your exact Vercel production origin |

`ALLOWED_ORIGINS` is an origin such as `https://your-object-detector.vercel.app`,
without a path. For multiple approved origins, separate them with commas. Do not
use `*`. Preview domains and custom domains must be added explicitly if needed.
CORS restricts browser access; it is not API authentication.

**The Blueprint explicitly uses `plan: free` (512 MB RAM).** No paid compute
plan is configured. Render Free sleeps after 15 minutes of inactivity and can
take about a minute to wake. Stay within the provider's free usage allowances;
if a payment or upgrade is requested, stop rather than choosing a paid option.
See [Render Free limits](https://render.com/docs/free).

The Docker image installs `requirements-hosting.txt` and runs ONNX Runtime,
OpenCV Headless, Pillow and Flask. It includes the committed 10 MB
`weights/pretrained/yolo11n.onnx` export, so PyTorch and Ultralytics are not
installed on the free server. The exported model retains the pretrained weights
and actual supported classes. Training remains a separate local/GPU activity.

The browser accepts source photos up to 30 MB / 100 MP, preserves their original
preview, and sends a JPEG copy resized to fit within 2560 x 2560. Render sets
`MAX_DECODE_PIXELS=12000000` to bound server memory use; direct API clients must
also resize images to at most 12 MP. Normal local use retains its 100 MP limit.
One Gunicorn worker handles requests sequentially with a 180-second timeout.

After deployment, open:

```text
https://YOUR-SERVICE.onrender.com/health
```

It should return `status: ok` and `model: ready`. The first model initialization
can take longer. Do not continue until the backend health check succeeds.
See [Render Blueprint settings](https://render.com/docs/blueprint-spec) and
[Flask hosting](https://render.com/docs/deploy-flask).

## 4. Connect the frontend to the backend

Edit the public configuration file `frontend/config.js`:

```javascript
window.OBJECT_DETECTOR_CONFIG = {
  apiBaseUrl: 'https://YOUR-SERVICE.onrender.com',
  hosted: true
};
```

Use HTTPS, with no `/detect` suffix and no trailing slash. This URL is public;
do not put passwords, access tokens or other secrets in this file. A Vercel
environment variable alone does not update this static configuration file.

Commit and push the change:

```bat
git add frontend/config.js
git commit -m "Connect frontend to Render API"
git push
```

Vercel redeploys the frontend. Open its production URL, check **Ready**, upload
a photo, then click **Analyze**. The hosted privacy text correctly explains that
photos are uploaded to the server and not kept by this app after processing.

The UI keeps the 30 MB / 100 MP limits and does not show model or confidence
controls. Camera JPG/MPO primary images are supported. The original pretrained
model remains selected because the small fine-tuning experiment failed its gate.

## 5. Troubleshooting

| Symptom | Check |
|---|---|
| Analysis service unavailable | Correct HTTPS URL in `frontend/config.js`; backend `/health` succeeds |
| Browser reports CORS failure | Render `ALLOWED_ORIGINS` exactly matches the frontend's origin; redeploy after changing it |
| Frontend 404 | Vercel Root Directory is `frontend`, Output Directory is `.` |
| Backend build fails | Render build logs; confirm the exported `.onnx` file is committed |
| Backend process is killed | Keep the free runtime, browser resizing and one worker; do not upgrade to paid compute |
| Upload gets 413 | File is no larger than 30 MB; check hosting-provider request limits too |
| Long first request | Model initialization or service startup; wait and retry |

Cloud-host request limits, performance and costs still need confirmation during
the first real deployment. The 30 MB allowance in our code does not override a
hosting provider's own limits.

## Updating the interface later

Edit `templates/index.html` and `static/`, then export the Vercel files:

```bat
cd /d D:\task\object_detection
.venv\Scripts\python.exe export_frontend.py
git add templates static frontend
git commit -m "Update interface"
git push
```

The export preserves an existing `frontend/config.js`, including your backend
URL. Backend code changes redeploy through Render. Local use still works through
`Start Object Detector.bat` or `python app.py`.

## Verification completed here

- 29 automated tests pass, including allowed/rejected origins, preflight and
  readable JSON validation errors for the approved frontend.
- A live HTTP test served the exported frontend and the real Flask/YOLO backend
  on different local ports, then performed an actual image upload with origin
  headers. The upload returned 200 and real detections; an unapproved origin
  returned 403. Results: `results/split_hosting.json`.
- Exported HTML contains no Jinja placeholders; both JavaScript files pass
  syntax checks. Local single-host inference remains supported.
- Docker is not installed in this Windows workspace, so the Linux container
  build, Gunicorn runtime, and Vercel/Render cloud deployment have not been run
  here. Confirm them using the first Render build and hosting smoke test above.

## Regenerating the cloud model

Only needed after deliberately choosing a different source model. Run this on
your development machine, never inside the free web service:

```bat
.venv\Scripts\python.exe -m pip install -r requirements-export.txt
.venv\Scripts\python.exe export_onnx.py
git add weights/pretrained/yolo11n.onnx
```

The ONNX model must be committed. `.pt` training checkpoints remain excluded.
The free cloud model was checked with real cat/dog and cow fixtures. The
Windows process used about 93 MB resident memory during this small check and
never imported PyTorch. This is an observed local measurement, not a guarantee
of cloud memory consumption or latency.
