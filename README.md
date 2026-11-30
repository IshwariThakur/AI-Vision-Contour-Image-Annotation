# Contour · AI-assisted image annotation

An AI-assisted image annotation platform with user-defined labels, evaluated through
an underwater marine-debris case study (TrashCan 1.0). Built for the AI Vision exam
project at SRH University Heidelberg.

**What it does.** Create a project, upload any images (photos, products, plants,
animals, street scenes, microscopy, documents ...), type your own labels and outline
objects. A Segment Anything model (SAM ViT-B) runs locally inside the app: you click an
object or drag a box, the model proposes its outline, and you accept, correct or reject
it and choose the label. SAM is class-agnostic: it finds the outline of whatever you
point at, without being fine-tuned for the user's images, and **you** assign the label.
Optionally, an open-vocabulary detector (Grounding DINO, also run locally) reads the
project's **own label names** and proposes boxes for them ("Find objects"); each box is
turned into an outline by SAM and checked by the person before anything is saved.
Nothing in the source code is tied to one dataset or label set.

**Case study.** Underwater robots could collect marine debris, but their detectors need
large labelled datasets, and deep-sea footage is slow to label (irregular objects, strong
blue-green cast, low contrast). The detailed evaluation (prompted SAM benchmark,
manual-vs-assisted study) uses TrashCan 1.0. The optional *underwater view* (colour
correction) exists for this kind of image only; it is off by default and never changes
the stored image.

## Status

| Feature | State |
|---|---|
| Any image domain: upload JPEG, PNG, WebP, BMP, TIFF; phone photos rotated upright from their EXIF tag; 16-bit / float images scaled to 8-bit; transparency filled white (so browser, model and exports see the same pixels) | implemented, tested (unit + browser) |
| User-defined labels per project: create, add, rename (objects keep the label), delete unused, used labels protected (merge into another label first); unique per project ignoring case | implemented, tested (unit + browser) |
| SAM on non-underwater images (products, pet, rocket launch site, grayscale coins, phone photo) through the app: click / box → mask → save → COCO export | tested with the real model (qualitative, see `tests/e2e/general_flow.py`) |
| Optional object finder: Grounding DINO (tiny) proposes boxes for the project's own label names; box → SAM outline → review; label mapping through the label's text tokens (no parsing of model text); manual trials refused by the server; waiting time counted | implemented; pipeline tested with a tiny random-weight model (unit + browser); real weights (revision in `SOURCE.json`) used on the author's general-purpose test images (qualitative, see report) and measured zero-shot on 50 TrashCan test images (`reports/final_detector_benchmark`, mAP50 0.069). Not used in the measured study. |
| Manual boxes and polygons, editing, undo, shortcuts | implemented, tested (unit + browser) |
| SAM-assisted segmentation: click / box prompts, positive and negative points, accept / correct / reject | implemented, tested with the real ViT-B model on CPU (unit + browser) |
| Masks stored as COCO RLE (holes and separate parts kept); boxes derived from the shape on the server | implemented, tested |
| Mask → editable polygon conversion with measured IoU and loss warning | implemented, tested |
| Geometry validation (finite, inside image, positive size, ≥ 3 distinct points, area, mask size, project class) | implemented, tested |
| History of model suggestions (model, checkpoint, settings, prompt, raw mask, timing, outcome) | implemented, tested |
| Study trials with a fixed mode (manual hides all AI tools), pause, tab-visibility logging, retry-safe event log | implemented, tested |
| Save state (Unsaved / Saving / Saved / Save failed), guarded navigation, final save before *Mark reviewed* | implemented, tested in the browser |
| Exports: COCO, YOLO detection, YOLO segmentation, semantic maps, instance maps, image classification, per split | implemented, tested |
| Dataset statistics, video-grouped split manifest, near-duplicate check, traceable import | implemented, tested on a synthetic TrashCan-like dataset |
| Evaluation: prompted SAM benchmark, annotation quality vs reference, effort report | implemented, tested on synthetic data |
| `python run.py` single-command start (UI + API on one port) | implemented, tested |
| Docker: one container with interface, API and models (`docker compose up`) | built and tested on the author's Windows laptop (Docker Desktop 4.99, CPU): see TESTED_VERSIONS.md |
| Retraining loop (training a model on the exported labels) | not implemented |

## Results (30 November 2026, laptop CPU)

Full details, tables and limitations are in the project report.

- **Simulated SAM benchmark** (`prompted_sam.py`, 50 random test-split images, 102
  objects, prompts generated from the reference masks): mean IoU 0.47 for one click,
  0.66 for a box with 10 % jitter, 0.74 after up to five corrective clicks; the
  underwater view made no clear difference. Encoder about 7.4 s per image, decoder
  about 0.06 s per prompt.
- **Object finder benchmark** (`detector_benchmark.py`, Grounding DINO tiny, zero-shot with
  only the 22 TrashCan category names as text; 50 random test-split images, 91 objects;
  this sample differs from the SAM benchmark's): mAP50 0.069 over the 16 categories present
  in the sample; at the app's default score of 0.3, 11 of 95 boxes correct (precision 0.12)
  and 11 of 91 objects found (recall 0.12); about 15 s per image on the laptop CPU. Best on
  plain words (starfish AP50 0.35), near zero for names that are not ordinary words
  (`rov`, `trash_unknown_instance`). The finder is therefore an optional helper, and every
  box it proposes is reviewed by the user.
- **Manual vs SAM-assisted pilot study** (one participant, the author; 4 sets of 12
  unseen test-split images; round 1 manual then assisted, round 2 the reverse order;
  Grounding DINO was not used; the logs contain no finder request): active time per
  labelled object 49 s manual vs 34 s assisted (round 1) and 61 s vs 25 s (round 2).
- **Quality, common box-level metric for every annotation type** (`box_quality.py`:
  each object's bounding box vs the reference box, IoU >= 0.5):

  | Round | Mode (annotation type) | Found, any label | Precision | Recall | F1 (label must match) |
  |---|---|---|---|---|---|
  | 1 | manual (boxes) | 5 of 14 | 0.25 | 0.14 | 0.18 |
  | 1 | assisted (masks) | 9 of 14 | 0.54 | 0.50 | 0.52 |
  | 2 | assisted (masks) | 11 of 12 | 0.18 | 0.17 | 0.17 |
  | 2 | manual (polygons) | 6 of 12 | 0.00 | 0.00 | 0.00 |

  Both rounds: 20 of 26 reference objects found with SAM, 11 of 26 by hand. Most
  remaining errors are category disagreements on ambiguous TrashCan classes, not
  outline errors (`study_diagnosis.py`). `annotation_quality.py` reports a second,
  mixed measure (mask IoU for masks and polygons, box IoU for boxes): 22 vs 10 of 26;
  because it mixes two metrics in round 1, it is only exploratory.
- Round 1 compared manual **boxes** with assisted **masks**; round 2 compared manual
  **polygons** with masks. Results are a pilot with one participant, not a general
  claim.

## Quick start on Windows (as used for this project: Python 3.11, CPU)

```bat
git clone https://github.com/IshwariThakur/AI-Vision-Contour-Image-Annotation.git
cd AI-Vision-Contour-Image-Annotation
python -m venv .venv
.venv\Scripts\activate
rem PyTorch CPU build first (a fresh environment has none; requirements.txt leaves torch out on purpose)
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r backend\requirements.txt -r backend\requirements-model.txt
mkdir weights
curl -L -o weights\sam_vit_b_01ec64.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
python backend\scripts\check_env.py
python run.py
```

Then open http://localhost:8000. The built web interface (`frontend/dist`) is part of the
repository, so Node.js is only needed to change the interface. The optional object finder
needs step 3 below.

## Run with Docker (one command)

Needs Docker Desktop (Windows / macOS) or Docker Engine (Linux). From the repository folder:

```bash
docker compose up
```

(The first run builds the image automatically; after changing the code use
`docker compose up --build`.) Then open http://localhost:8000. The first build downloads Python packages (about
1-2 GB image); the first start downloads the SAM checkpoint (375 MB) into `weights/` and
checks its SHA-256. Projects are kept in `docker-data/` (separate from `data/`, so a
Docker run never touches the database of a local `python run.py` run). The optional
object finder is used when `weights/grounding-dino-tiny/` exists. Stop with Ctrl+C or
`docker compose down`. The container runs on CPU and is only reachable from this computer.

## Setup (DataLab kernel or any Python 3.10+ environment)

Use the Python interpreter that already has a working PyTorch (and CUDA) install.
No extra virtual environment is needed.

```bash
git clone https://github.com/IshwariThakur/AI-Vision-Contour-Image-Annotation.git && cd AI-Vision-Contour-Image-Annotation

# 1. packages (loose version ranges: they do not downgrade numpy or torch)
python -m pip install -r backend/requirements.txt -r backend/requirements-model.txt
#    if `python -c "import cv2"` already works, delete the opencv line first

# 2. SAM ViT-B checkpoint from Meta (375 MB), once
mkdir -p weights
wget -O weights/sam_vit_b_01ec64.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
sha256sum weights/sam_vit_b_01ec64.pth      # starts with ec2df6273261

# 3. optional object finder (Grounding DINO, about 0.7 GB): dry run first, then install + download once
python -m pip install --dry-run -r backend/requirements-detector.txt
python -m pip install -r backend/requirements-detector.txt
(cd backend && python -m scripts.download_grounding_dino)     # -> weights/grounding-dino-tiny + SOURCE.json

# 4. check
python backend/scripts/check_env.py

# 5. start (uses the committed build in frontend/dist; Node.js 20+ only to rebuild the UI)
python run.py --data-dir /path/to/vault/annotator-data
```

Open `http://localhost:8000` (or through your DataLab/Jupyter proxy, e.g.
`/user/<name>/proxy/8000/`; the UI uses relative paths so a path prefix works).
By default the server only listens on 127.0.0.1. `--host 0.0.0.0` makes it reachable
from other machines; the app has no login, so only do that on a private network.

Settings (environment variables or `run.py` options): `DATA_DIR`, `SAM_CHECKPOINT`,
`SAM_MODEL_TYPE` (`vit_b`), `SAM_DEVICE` (`auto` / `cuda` / `cpu`), `SAM_CACHE_SIZE`.
Without the checkpoint, manual labelling works and the AI panel says why it is off.

Development mode with hot reload: `uvicorn app.main:app --reload` in `backend/` and
`npm run dev` in `frontend/` (port 5173, forwards `api/` to port 8000).

## Dataset workflow (TrashCan 1.0)

```bash
cd backend
# counts computed from the JSON files (use these in the report, not README tables)
python -m scripts.dataset_stats --coco train=<.../instances_train_trashcan.json> \
    val=<.../instances_val_trashcan.json> --out ../reports/dataset

# experimental split: every source video stays in ONE split; the best of 300 random
# video-level splits is kept (category coverage first); exact duplicates (MD5) and the
# closest cross-split pairs (256-bit dHash, saved as images to inspect) are reported
python -m scripts.make_splits --coco train=<train.json> val=<val.json> \
    --images-root <folder with train/ and val/> --out ../reports/splits

# import images (not the labels) with origin + experimental split
python -m scripts.import_coco --coco <val.json> --images <val folder> --official-split val \
    --manifest ../reports/splits/split_manifest.csv --only-split test \
    --project-name "TrashCan test" --limit 100 --report ../reports/import_test.json

# manual-vs-assisted study: two sets of DIFFERENT but similar images (no shared video,
# practice videos excluded, balanced object count / categories / size), each imported
# into its own project without labels, so every measured task starts unlabelled
python -m scripts.study_sets --coco <train.json> <val.json> \
    --manifest ../reports/splits/split_manifest.csv --exclude-videos-from-db ../data/annotator.db \
    --per-set 15 --out ../reports/study_sets
python -m scripts.import_coco --coco <train.json> --images <train folder> --official-split train \
    --manifest ../reports/splits/split_manifest.csv --files ../reports/study_sets/set_A.txt \
    --project-name "Study manual"          # then the same with <val.json> and --project-id <that id>
```

The official TrashCan train and val files share most source videos, so frames from
the same dive appear in both. Results on the official split can be reported for
comparison, but the video-grouped manifest is the stricter, independent evaluation.

## Using the app

The interface is called **Contour** (image annotation workspace).

1. **Projects page:** **+ New project** asks for a name and your own labels (comma
   separated, e.g. `shoe, bag, watch`). Each card shows a contact sheet of real
   thumbnails, "N images · N reviewed", a progress bar and what is left to do.
2. **Project page:** upload images by drag and drop (JPEG, PNG, WebP, BMP, TIFF; phone
   rotation, 16-bit, transparency and CMYK are normalised on upload). The tabs:
   - **Images:** a grid of cropped thumbnails, filtered by *Not started / In progress /
     Reviewed*. A wrongly uploaded image is removed with the × on its thumbnail (images
     used in a study trial are kept, so no measured data is lost).
   - **Labels:** **Rename / delete**. A label used by objects cannot be deleted directly;
     its objects and tags can be moved to another label first.
   - **Study:** start a **trial** with a participant id and a mode. *Manual* hides every
     AI tool (and the server refuses model requests); *assisted* offers SAM and the
     object finder. The mode cannot change during a trial; ending it and starting a new
     one creates a separate record. Without a trial the app runs in free mode (all
     tools, not measured).
   - **Export:** the zip contains `export_report.json`. When an export needs a decision
     (box-only objects for segmentation formats, masks too small or thin to become a
     YOLO polygon), the app lists the affected objects with links to fix them, or
     exports without them and names them in the report.

   **Continue annotating** opens the first image that is not reviewed yet. Deleting a
   project is in the **⋯** menu and asks for confirmation. COCO datasets can also be
   imported with their label names (`scripts/import_coco.py`).
3. **Editor.** Tool rail on the left, canvas in the centre (always the full image), side
   panel on the right (can be hidden), status bar below (zoom, Fit image, all labels,
   fill strength, underwater view, Shortcuts).
   - **Outline object (A):** click an object (green point), right- or Shift-click to
     exclude an area (red point), drag for a box prompt; every new point refines the
     suggestion. The review card shows the label (changeable in the dropdown),
     **Accept as ‹label›** (Enter) and **Reject** (Esc).
   - **Find objects (G)**, if the optional finder is installed: it looks for all labels
     of the project (or only the selected one, under *Search options*) and draws dashed
     boxes. **Review** on a row, or **Review next suggestion (N)**, sends a box to SAM as
     a box prompt with its label preselected; × dismisses a wrong box. Plain words work
     best as label names ("plastic bottle" rather than "obj_07"); underscores are read
     as spaces.
   - Boxes (B) and polygons (P) are drawn by hand; masks can be converted to editable
     polygons (the shape change is measured and stored with the object).
   - Accepted objects have a thin solid outline, suggestions a dashed one, the selected
     object a thicker one with its label tag, so the state never depends on colour alone.
4. **Mark reviewed & next (D)** saves the latest version, marks the image reviewed and
   opens the next one. An image with no objects needs an explicit "none of the project
   labels is present" confirmation. If the saved objects or tags of a reviewed image
   change later, it goes back to "in progress" (and loses "confirmed empty") until it is
   marked reviewed again, so an edited image is never exported as reviewed or as
   "nothing present". The save state is always shown: Unsaved changes / Saving… /
   Saved / Save failed.

| Key | Action |
|---|---|
| A / V / B / P | outline object (AI) / select & edit / box / polygon |
| G / N | find objects / review the next suggestion |
| Enter / Esc | accept / reject the AI suggestion (close / cancel a polygon) |
| 1–9 | active label (in select mode: relabel the selected object) |
| Del, Ctrl+Z | delete, undo |
| E / L / F | optional underwater view / all label names / fit |
| Ctrl + scroll (or pinch) | zoom; plain scroll or Space + drag moves the image |
| S / D / ← → | save / mark reviewed & next / previous, next image |

## How it works

```
browser (React + Konva canvas)
   │  relative api/ calls
   ▼
FastAPI backend ───────────── SQLite (projects, classes, images, image_tags,
   │                                   annotations, suggestions, trials, events)
   ├─ SAM service (segment-anything, local checkpoint, LRU cache of image embeddings)
   ├─ upload normalisation (EXIF rotation, TIFF, 16-bit, transparency → one consistent image)
   ├─ validation (geometry against the real image)
   ├─ masks (COCO RLE, contours, exact even-odd rasterisation, mask → polygon + IoU)
   ├─ optional underwater view (gray-world white balance + CLAHE on the V channel of HSV)
   └─ exporters
```

**SAM.** The image encoder runs once per image and view (raw or enhanced) and the
embedding is cached; each click only runs the light prompt decoder. A single click
returns three candidate masks and the one with the highest predicted IoU is kept;
refinement clicks feed the previous low-resolution logits back to the model. The
checkpoint is loaded with `torch.load(weights_only=True)`. Every request is stored as a
*suggestion* with model name, checkpoint hash, settings, the prompt, the raw mask,
encoder/decoder time and its outcome (pending, accepted, rejected, superseded by a
refinement). Accepted objects keep a link to their suggestion and an `edited` flag
that turns on when the user changes the shape or class afterwards.

**Masks.** Objects from SAM are stored as masks (COCO RLE), so holes (e.g. a net) and
separate parts survive. A polygon made from a mask is a separate, explicitly derived
annotation whose conversion IoU is recorded.

### Exports

| Format | Content | Box-only objects |
|---|---|---|
| `coco` | COCO instances per split; masks as RLE, polygons as polygons | kept as boxes, empty segmentation |
| `yolo-detect` | one box per object (boxes of shapes derived); corners clipped first | included |
| `yolo-seg` | polygons; masks converted with per-object IoU in the report | need an explicit decision: skipped, never turned into rectangles |
| `semantic` | PNG per image: 0 = background of a reviewed image, k = class, 255 = ignore | area set to 255 (after decision) |
| `instance` | 16-bit PNG with one id per object + JSON listing + COCO | left out (after decision) |
| `classification` | CSV: user tags, classes from reviewed objects, confirmed-empty flag | counted |

Images are grouped into `train/`, `val/`, `test/` and `unsplit/`. A YOLO `data.yaml` is
only written when train and val exist and nothing is unsplit. Overlaps in semantic and
instance maps: larger objects are painted first, so smaller ones stay on top; the number
of overwritten pixels is reported.

## Evaluation

All scripts are in `backend/evaluation/` and write CSV + JSON + Markdown.

| Script | Measures |
|---|---|
| `prompted_sam.py` | SAM as an **assisted** segmenter: mask IoU / Dice for a one-click prompt, a box prompt (exact reference box = upper bound; `--box-jitter 0.1` simulates a looser hand-drawn box) and up to N corrective clicks (NoC@85/90), per category, object size and view (raw / enhanced); encoder and decoder time on your hardware. Prompts are simulated from the reference masks; the model never sees them. This is not automatic detection. |
| `detector_benchmark.py` | the object finder zero-shot: only the dataset's category **names** are given; AP50, precision / recall at the app's default score, IoU of correct boxes and time per image, per category; works on any COCO-format dataset (crowd regions ignored) |
| `annotation_quality.py` | the app's annotations vs separate reference labels: precision / recall / F1 at IoU 0.5 and matched IoU for the **final reviewed** objects, and separately the **raw** SAM masks of accepted suggestions, plus suggestion outcomes (accepted unchanged / edited / rejected / superseded) |
| `box_quality.py` | the same box-level metric for every annotation type (boxes as drawn, polygons and masks by their extent) vs reference boxes: objects found with any label, and class-aware precision / recall / F1 |
| `study_diagnosis.py` | why app and reference disagree: every object grouped as match, other label, loose outline, partial overlap, missed or not in the reference; side-by-side pictures per image |
| `effort_report.py` | per trial and image: total time, active time (minus pauses, hidden tab, idle gaps over 60 s), model waiting time, clicks, edits, accept/reject; manual vs assisted per object. Waiting for the model always counts as task time (never as hidden or idle); only the explicit Pause is a break |

```bash
cd backend
# command used for the reported SAM benchmark (results in reports/final_sam_benchmark)
python -m evaluation.prompted_sam --coco <train.json> <val.json> --images <train folder> <val folder> \
    --manifest ../reports/splits/split_manifest.csv --split test --limit-images 50 --seed 42 \
    --checkpoint ../weights/sam_vit_b_01ec64.pth --device auto --variants raw enhanced \
    --prompts point box clicks --box-jitter 0.1 --out ../reports/final_sam_benchmark
# command used for the reported object finder benchmark (results in reports/final_detector_benchmark)
python -m evaluation.detector_benchmark --coco <train.json> <val.json> --images <train folder> <val folder> \
    --manifest ../reports/splits/split_manifest.csv --split test --limit-images 50 --seed 42 \
    --model-dir ../weights/grounding-dino-tiny --device auto --out ../reports/final_detector_benchmark
python -m evaluation.annotation_quality --project-id 1 --coco <val.json> <train.json> --out ../reports/quality
python -m evaluation.effort_report --project-id 1 --out ../reports/effort
```

## Where to find the submission materials

| Material | Where |
|---|---|
| Project report | Moodle (PDF) |
| Demo video | Moodle |
| Exported annotation dataset (COCO with images) | `dataset/export_check/` |
| Split manifest used for all experiments | `reports/splits/split_manifest.csv` |
| Study sets (image lists) | `reports/study_sets/`, `reports/study_sets_2/` |
| Effort and quality results of the study | `reports/effort_*`, `reports/quality*`, `reports/box_quality/`, `reports/diagnosis/` |
| SAM benchmark (summary and per-object results) | `reports/final_sam_benchmark/` |
| Object finder benchmark (summary and every detection) | `reports/final_detector_benchmark/` |
| Study database (for re-running the scripts) | `study_data/study_annotator.db` |
| Tested environments | `TESTED_VERSIONS.md` |

## Reproduce the study results

`study_data/study_annotator.db` is an extract of the app database with only the four
study projects (48 TrashCan test-split images: their annotations, model suggestions,
trials and every logged interaction event). Nothing else from the author's own projects
is included. With the TrashCan 1.0 JSON files from the dataset's download page:

```bash
cd backend
python -m evaluation.effort_report --db ../study_data/study_annotator.db --project-id 11 --out ../reports/effort_manual
python -m evaluation.effort_report --db ../study_data/study_annotator.db --project-id 12 --out ../reports/effort_assisted
python -m evaluation.effort_report --db ../study_data/study_annotator.db --project-id 14 --out ../reports/effort2_assisted
python -m evaluation.effort_report --db ../study_data/study_annotator.db --project-id 13 --out ../reports/effort2_manual
python -m evaluation.annotation_quality --db ../study_data/study_annotator.db --project-id 11 --coco <train.json> <val.json> --out ../reports/quality_manual
python -m evaluation.box_quality --db ../study_data/study_annotator.db --project-id 11 12 13 14 --coco <train.json> <val.json> --out ../reports/box_quality
```

(`annotation_quality` likewise for projects 12, 13 and 14.) Projects 11 and 13 are manual,
12 and 14 assisted; round 1 = 11 then 12, round 2 = 14 then 13. The SAM benchmark runs
directly on the dataset (`prompted_sam.py`, command in [Evaluation](#evaluation));
the picture sheets of `study_diagnosis.py` also need the images in the database's
`images` folder.

## Tests

```bash
cd backend
pip install -r requirements-dev.txt
pytest -q                                                    # 65 tests (64 run, 1 skipped: the real-SAM test needs SAM_TEST_CHECKPOINT); fake SAM, tiny random-weight detector (built on first run; needs transformers)
SAM_TEST_CHECKPOINT=../weights/sam_vit_b_01ec64.pth pytest -q   # + real SAM test
```

`tests/e2e/assisted_flow.py` is a browser test (Playwright + Chrome) of the full flow:
assisted trial with real SAM (click, negative click, accept, reject), manual box,
mask→polygon, guarded navigation, pause/resume, *Mark reviewed* on an empty image, manual trial
without AI tools, and the yolo-seg export decision. Setup steps are in the file.
`tests/e2e/general_flow.py` (real SAM) creates a project from scratch in the UI with its own
labels, uploads ordinary photos (one stored sideways by a phone), renames / deletes /
merges labels, outlines a cup and a spoon with a click and a box, and exports COCO.
`tests/e2e/detector_flow.py` runs the object finder in the browser (G finds boxes, N outlines the best box with SAM, Enter / Esc / × decide, manual trials have no finder and the server refuses).
`tests/e2e/review_flow.py` runs after `assisted_flow.py`: editing a finished image reopens it, a measured
trial warns on an already-labelled image, End trial saves first, and a 1-pixel mask gives
an export decision instead of an error.

## Limitations

- The object finder is zero-shot: we did not fine-tune it on the user's labels or on
  deep-sea images, so it misses objects and proposes wrong boxes, especially for unusual
  label names and dark, low-contrast footage. Every box is reviewed; it is a starting
  point, not automatic annotation. On a laptop CPU one search takes several seconds.

- SAM proposes outlines, not labels: the person chooses the label for every object. The
  check on other image types is a small qualitative demonstration, not a benchmark;
  thin, transparent or low-contrast objects and objects made of several parts often need
  correction clicks.
- Not supported: HEIC (iPhone default; export as JPEG or set the camera to "Most
  Compatible"), DICOM and other medical formats, video files, multi-page documents
  (only the first page of a multi-page TIFF is used).

- The Docker image runs on CPU only.
- On the laptop CPU the SAM image encoder takes about 7–10 s per new image (ViT-B); the decoder about 0.06 s.
- YOLO segmentation cannot store holes or several parts per object; such objects are
  reported as lossy. Use COCO or the instance/semantic maps for exact masks.
- Self-intersecting polygons are not rejected.
- One user at a time; no accounts.
- Effort times come from browser timestamps; hidden-tab detection relies on the
  browser's visibility API.

## Images used

- Study and benchmarks: TrashCan 1.0 (see References).
- General-purpose test projects (kept locally, not in this repository): 45 images, 20 of
  them the author's own photos and 25 AI-generated test images made with Google Gemini
  (file names beginning `Gemini_Generated_Image`, Gemini's visible mark kept unchanged).
- Published annotation dataset ("Export check", `dataset/export_check/`): 6 of the author's own photos only.

## Use of AI coding assistance

I used Claude (Anthropic), an AI assistant, during this project. It wrote most of the
program code (server, interface, scripts and tests) from my requirements and
corrections, proposed the study design and the evaluation scripts, and helped draft the
report. My own work: the topic and case study, requirements and design decisions,
installing and running the system, downloading and checking the models, collecting and
labelling all images, taking part in the study, running every evaluation and checking
the results. The application itself calls no external AI service; both models run
locally.

## References

- Kirillov et al. (2023). *Segment Anything*. ICCV. Code and checkpoints: github.com/facebookresearch/segment-anything (Apache 2.0).
- Liu et al. (2023). *Grounding DINO: Marrying DINO with Grounded Pre-Training for
  Open-Set Object Detection*. arXiv:2303.05499. Weights: huggingface.co/IDEA-Research/grounding-dino-tiny
  (licence and exact revision recorded in `weights/grounding-dino-tiny/SOURCE.json`), run with
  Hugging Face Transformers (Wolf et al., 2020).
- Hong, Fulton, Sattar (2020). *TrashCan: A Semantically-Segmented Dataset towards Visual Detection of Marine Debris*. arXiv:2007.08097. Images: JAMSTEC J-EDI. Free for academic use.
- Lin et al. (2014). *Microsoft COCO*: annotation format and RLE (pycocotools).
- Algorithms: gray-world white balance (Buchsbaum, 1980); CLAHE (Zuiderveld, 1994);
  Douglas–Peucker simplification (OpenCV `approxPolyDP`); contour tracing (Suzuki & Abe,
  1985, OpenCV `findContours`); shoelace formula; difference hash (dHash) for
  near-duplicates; clicks-to-IoU (NoC) from interactive segmentation (Xu et al., 2016).
- Libraries: FastAPI, Pydantic, Uvicorn, NumPy, OpenCV, Pillow, pycocotools, PyTorch,
  segment-anything, Transformers (optional), React, Konva / react-konva, Vite.
