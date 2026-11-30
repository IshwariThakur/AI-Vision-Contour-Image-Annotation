# Changes in 0.5.4 (one-command Docker start, projects page)

- `docker compose up` builds and starts one container with the interface, the API and the
  local models (`Dockerfile`, `docker_start.py`); the SAM checkpoint is downloaded and
  verified on first start if missing. Projects live in `docker-data/`. Built and tested on
  the author's Windows laptop (Docker Desktop 4.99). The old untested two-container files
  were removed.
- Projects page: 220 px previews; finished projects show "✓ Reviewed" without a progress
  bar; sort by name, recently updated or most to review (remembered per browser);
  darker secondary text; new logo and subtitle "AI-assisted image annotation".
- `frontend/dist` is committed, so `python run.py` needs no Node.js.
- `study_data/study_annotator.db`: the four study projects for reproducing the results.

Verified: 64 backend tests pass (1 skipped without SAM_TEST_CHECKPOINT), all four browser
tests pass.

# Changes in 0.5.2 (export fixes, editor hints, evaluation)

- YOLO exports quote label names in `classes.yaml` / `data.yaml`, so labels such as
  `red: cup`, `yes` or `#fragment` stay exactly as typed (tested by reading the file back
  with a YAML parser).
- Semantic export refuses projects with more than 254 labels with a clear message
  (0 = background, 255 = ignore); other formats are unaffected (tested at 254 and 255).
- Editor: a hint over the canvas explains the Polygon and Box tools (finish by clicking the
  first point, double-click or Enter; Backspace removes a point; Esc cancels); the first
  point grows when a click would close the polygon. The review card's Accept button no
  longer overflows with long label names.
- New evaluation scripts: `box_quality.py` (one box-level metric for boxes, polygons and
  masks) and `study_diagnosis.py` (why app and reference disagree, with pictures).
- README: results of the study and the SAM benchmark, truthful AI-assistance statement,
  test counts as actually run.

Verified: 64 backend tests pass (1 skipped without `SAM_TEST_CHECKPOINT`; passes with it),
all four browser tests pass with the real SAM model.

# Changes in 0.5.1 (project cards)

- Project cards: every preview is 230 px high with equal cells, so titles, progress bars and links line up; long names are shortened with "…"; "6 projects" (or "2 of 6 projects" while searching).
- **Use as cover** on each image (Images tab): choose up to four images for the project card; without a choice the card shows the first images. Stored in a new table `project_covers`; existing databases get it automatically.
- Header: the projects page no longer shows "Free labelling · not measured"; the study log status is shown only during a trial or while events are waiting.

Verified: 61 backend tests (1 skipped), all four browser tests, screenshots.

# Changes in 0.5.0 (Contour interface)

Only the interface changed. Annotation logic, coordinates, saved data, the study event
log and the export formats are the same as in 0.4.0; existing databases open unchanged.

| What | How |
|---|---|
| Look | calm palette (warm background, white cards, forest-green primary, dark canvas), system font, label colours only as swatches and outlines, no gradients |
| Projects page | **+ New project** dialog; cards with a contact sheet of real thumbnails, images · reviewed, progress bar, state line, search |
| Project page | header with progress, **Upload images** and **Continue annotating**; tabs Images · Labels · Study · Export; filters All / Not started / In progress / Reviewed; cropped thumbnails (`GET /api/images/{id}/thumb`, cached JPEG, longest side 360 px) with name and status; Delete project moved into the ⋯ menu |
| Editor layout | top bar (back, file name, position "3 / 40", save state, ‹ ›, **Mark reviewed & next**, never wraps); 56 px tool rail with icons and tooltips naming tool and shortcut; side panel 330 px, can be hidden; status bar with zoom %, Fit image, all labels, fill strength, underwater view, Shortcuts |
| AI panel | two actions, **Outline object** and **Find objects**; instructions only while the tool is active; review card with a label dropdown beside **Accept as ‹label›** and **Reject**; compact suggestion rows (swatch · label · score · Review · ×); search options and model details folded away |
| Canvas | accepted objects solid, suggestions dashed, selection thicker; label tags with a dark background on the selected object (all with *All labels*); suggestion boxes tagged only with *All labels*; adjustable fill strength; **Ctrl + scroll / pinch zooms, plain scroll pans** (no more accidental zoom from the touchpad) |
| Wording | "class" → "label", "Done" → "reviewed" in the interface; disabled buttons say why in their tooltip |

Verified: 60 backend tests pass (1 skipped); all four browser tests (assisted trial with
real SAM, review safeguards, general-purpose project, object finder) pass with the new
selectors; screenshots checked for every page.

# Changes in 0.4.0 (optional open-vocabulary object finder)

| What | How | Where |
|---|---|---|
| Find objects by the project's own label names | Grounding DINO (IDEA-Research/grounding-dino-tiny) run locally with Transformers; downloaded once by `scripts/download_grounding_dino.py` (records revision, licence, weights SHA-256 in SOURCE.json) | `app/detector.py`, `requirements-detector.txt` |
| Reliable label mapping | one forward pass for all labels; each box gets the label whose own text tokens score highest (character offsets of the prompt); prompts split at the text limit; clip, drop tiny boxes, remove duplicates; refuses to run if processor and tokenizer disagree | `app/detector.py` |
| Review workflow | boxes are pending detections (new table `detections`, added without changing existing tables); **N** sends a box to SAM as a box prompt with its label preselected; accept/reject of the outline decides the box; × dismisses; G/N shortcuts | `app/main.py`, `Annotate.jsx`, `AnnotationCanvas.jsx` |
| Study rules | the server now refuses SAM **and** detector requests inside manual trials (before: only hidden in the UI); finder waiting time counts as task time; box decisions in the effort report | `app/main.py`, `effort_report.py` |
| Evaluation | `detector_benchmark.py`: zero-shot AP50 / precision / recall per category from category names, on any COCO-format dataset | `evaluation/` |
| Optional | without Transformers or the model folder the app works as before (the panel says why) | |

Verified here: 59 backend tests, incl. a tiny Grounding DINO with random weights (same
architecture, processor and folder layout) through the API; browser tests
`detector_flow.py` (finder + real SAM) and the three earlier ones. Not verifiable here:
accuracy of the real weights (Hugging Face is not reachable from this environment).

# Changes in 0.3.2

- `prompted_sam.py` skips COCO "crowd" regions (`iscrowd=1`, groups rather than single
  objects) and counts them under `skipped`, so the benchmark also runs on general COCO
  datasets. TrashCan has none: its results do not change.

# Changes in 0.3.1

- Delete a single image (× on its thumbnail, with confirmation): removes the file, its
  objects, tags and model suggestions. An image opened during a study trial is kept
  (409), because deleting it would delete measured study events. Tested (unit + browser).

# Changes in 0.3.0 (general-purpose platform, professor's clarification of 28 Nov)

| Requirement | What changed | Where |
|---|---|---|
| Any image domain | Uploads are normalised once so browser, model and exports see the same pixels: EXIF-rotated phone photos are stored upright (before, SAM read them rotated and masks did not fit), TIFF converted to PNG, 16-bit / float scaled to 8-bit, transparency filled white, CMYK / palette to RGB; plain files stay byte for byte. WebP accepted. Exported files get the extension of their real content | `app/imageio.py`, `app/main.py`, `app/export.py` |
| User-defined labels, managed per project | Rename (objects keep their label, reviewed images stay reviewed), delete unused, used labels protected with counts, explicit merge into another label; labels unique per project ignoring case; label counts on the project page | `app/main.py` (`PATCH/DELETE /api/classes/{id}`), `ProjectView.jsx` |
| No dataset assumptions | Neutral app name and examples; COCO categories no longer get a supercategory guessed from "trash_bag"-style names; importer names the dataset from the file (or `--dataset-name`), video ids optional (`--video-regex ''`); quality evaluation matches renamed imported labels through their original category id | `App.jsx`, `Projects.jsx`, `export.py`, `import_coco.py`, `annotation_quality.py` |
| AI that generalises | AI segment is the default tool wherever AI is allowed (before: only in assisted trials); falls back to Box if no model is available. Underwater colour correction renamed "Underwater view", optional, off by default | `Annotate.jsx` |
| Evidence | Real SAM on non-underwater images through the API and the UI (`tests/e2e/general_flow.py`) | |

Verified here: 47 backend tests (+ the real-SAM test), the three browser tests
(`general_flow.py`, `assisted_flow.py`, `review_flow.py`) with the real model on CPU.

# Changes in 0.2.4 (second review)

| # | Point | What changed | Where |
|---|---|---|---|
| 1 | Editing a finished image | When the saved objects (class or shape) or tags of a Done image change, it returns to `in_progress`, loses `empty_confirmed` and its review time; the editor shows a banner asking to press Done again. Done with no objects still needs the "none present" confirmation | `app/main.py` (`_reopen_if_changed`), `Annotate.jsx` |
| 2 | AI waiting time | Model waiting is measured from `sam_request` to its response and is never subtracted as hidden or idle time; only an explicit Pause is a break. Report has total, active, paused, model wait (server time) and the browser round-trip sum. 20 s work + 90 s wait = 110 s (test) | `evaluation/effort_report.py` |
| 3 | Tiny masks in YOLO export | A 1-pixel-high mask collapsed during polygon simplification and crashed the export. Now: fallback to the unsimplified outline; masks whose polygon would be < 1 px² are listed before anything is written (409, `decision: unconvertible`, with image links); `unconvertible=skip` leaves them out and names them in `export_report.json`; COCO keeps them as RLE. Convert-to-polygon gives a clear message instead of failing | `app/masks.py`, `app/export.py`, `ProjectView.jsx` |
| 4 | F1 without matches | F1 = 2TP / (2TP + FP + FN): 0 when predictions and references exist but none match; undefined only when there are neither | `evaluation/annotation_quality.py` |
| 5 | Clean study tasks | (The importer never copies reference labels.) A measured trial that opens an already-labelled image for the first time shows a warning and logs `prelabelled_warning` | `Annotate.jsx`, `trial.js` |
| 5–6 | Fair study sets | `study_sets.py` picks two image sets of similar difficulty (no shared video, practice videos excluded, balanced objects / categories / object size; statistics in `study_sets.json`); `import_coco --files` imports exactly one set into its own project | `scripts/study_sets.py`, `scripts/import_coco.py` |
| – | End trial | Saves the current image first (and refuses to end the trial if that save fails), so work done in a trial is recorded inside it | `App.jsx`, `nav.js` |

Verified here: 34 backend tests (incl. the real SAM model on CPU), both browser tests
(`assisted_flow.py`, `review_flow.py`), and both report scripts on the browser-test database.

# Changes in 0.2 (review points 1–15)

| # | Review point | What changed | Where |
|---|---|---|---|
| 1 | Real AI assistance | SAM ViT-B runs locally (official `segment-anything`, downloaded checkpoint). Click / negative click / box prompts, refinement with previous logits, accept / correct / reject in the editor | `app/sam_service.py`, `POST api/images/{id}/sam`, `pages/Annotate.jsx` |
| 2 | Store masks properly | New `mask` kind stored as COCO RLE; box and area derived from the mask on the server; holes and parts kept; mask→polygon is an explicit, measured conversion (IoU, loss message stored in `derived_from`) | `app/masks.py`, `app/validation.py`, `api/geometry/mask-to-polygon` |
| 3 | No boxes as segmentation | yolo-seg / semantic / instance refuse box-only objects until the user decides (`box_only=skip`); semantic maps mark those areas 255 = ignore | `app/export.py` |
| 4 | Geometry validation | Finite numbers, positive size, inside the image, ≥ 3 distinct points, area ≥ 1 px², mask size = image size, non-empty, class in project; save is all-or-nothing. Canvas clamps moves/resizes and rejects degenerate polygons. YOLO boxes: corners clipped first | `app/validation.py`, `AnnotationCanvas.jsx`, `export.yolo_box` |
| 5 | Train/val export | Images grouped by their stored split; `data.yaml` only when train and val exist and nothing is unsplit | `app/export.py` |
| 6 | Video overlap | Video-grouped experimental split manifest with category coverage and dHash near-duplicate check; original files untouched; stats computed from JSON | `scripts/make_splits.py`, `scripts/dataset_stats.py` |
| 7 | Model-quality evaluation | Prompted SAM benchmark (IoU, Dice, NoC, timing, raw vs enhanced); final vs raw quality against references | `evaluation/prompted_sam.py`, `evaluation/annotation_quality.py` |
| 8 | Real manual vs assisted | Trials with participant + fixed mode; manual hides all AI controls; changing mode means a new trial | `trial.js`, `ProjectView.jsx`, `App.jsx` |
| 9 | Effort logger | Task start/complete/leave, pause/resume, tab visibility, model request/response/error with client time, accept/reject, stable annotation uids, correction handles; queue kept in localStorage and retried; server dedupes by event uid; report with total, active, waiting time | `logger.js`, `api/events`, `evaluation/effort_report.py` |
| 10 | Saving and navigation | Every route goes through a guard that saves first and stays on failure; keepalive save as safety net; Done saves until no newer edits remain and disables the editor; visible Unsaved / Saving / Saved / Save failed | `nav.js`, `Annotate.jsx` |
| 11 | Suggestion history | `suggestions` table: model, checkpoint hash, settings, prompt, raw mask, timing, status, linked annotation; annotations keep `suggestion_id` and `edited` | `app/db.py`, `app/main.py` |
| 12 | Four outputs | Image tags (user) vs classes from reviewed objects; detection; semantic map (0 / class / 255); instance id map; "no objects" only with an explicit confirmation on Done | `app/export.py`, `Annotate.jsx` |
| 13 | Importer traceability | Original image id, file name, official split, video id, experimental split, original category ids; report of missing / duplicate / unreadable / not-in-manifest files | `scripts/import_coco.py` |
| 14 | Environment | `python run.py` uses the current interpreter (DataLab kernel), one port, works behind a path prefix; loose requirement ranges; torch not reinstalled; `check_env.py`; Docker marked untested, GPU block documented | `run.py`, `requirements*.txt`, `TESTED_VERSIONS.md` |
| 15 | README | Implemented / tested / untested separated; setup, dataset workflow, evaluation reproduction, citations, AI-assistance note | `README.md` |

Database schema changed (version 2). A database from 0.1 is refused with a clear
message; it only held test data, so delete `data/annotator.db`.

Verified here (v0.2.3, incl. image warm-up): 27 backend tests (one with the real SAM model on CPU), the SAM
benchmark and both report scripts on a synthetic TrashCan-like dataset, a browser
test of the full assisted and manual flow, and a browser test of a failed save.
Not verified: Docker, GPU execution, the real TrashCan data.
