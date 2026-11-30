"""Browser end-to-end test for review-state and export safeguards (Playwright + Chrome).
Not part of the pytest run. Run it after assisted_flow.py on the same data
(image 1 is then Done with several objects):

    E2E_BASE=http://localhost:8765 E2E_DB=.../annotator.db python tests/e2e/review_flow.py

Checks:
1. Deleting an object on a Done image and saving reopens the image (banner,
   status in_progress); Done again finishes it.
2. A measured trial that opens an already-labelled image shows a warning.
3. End trial saves unsaved work first (inside the trial).
4. yolo-seg export with a 1-pixel mask: a decision listing the object with a
   link, skip -> download, and the report names the skipped object."""
import io
import json
import os
import sqlite3
import urllib.request
import zipfile

import numpy as np
from playwright.sync_api import sync_playwright
from pycocotools import mask as mask_utils

BASE = os.environ.get("E2E_BASE", "http://localhost:8765")
DB = os.environ["E2E_DB"]
OUT = os.environ.get("E2E_OUT", "e2e_out")
errors, dialogs = [], []


def api(path, method="GET", body=None):
    req = urllib.request.Request(f"{BASE}/{path}", method=method,
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))


def status(iid):
    return api(f"api/images/{iid}")["status"]


def step(msg):
    print("--", msg, flush=True)


with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ.get("CHROME", "/usr/bin/google-chrome"), args=["--no-sandbox"])
    page = b.new_page(viewport={"width": 1500, "height": 900}, accept_downloads=True)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: m.type == "error" and "409" not in m.text and errors.append(m.text))
    page.on("dialog", lambda d: (dialogs.append(d.message), d.accept()))

    step("1. edit a Done image -> reopened")
    assert status(1) == "done"
    n_before = len(api("api/images/1/annotations"))
    page.goto(f"{BASE}/#/annotate/1")
    page.wait_for_selector(".ann-row")
    page.keyboard.press("v")
    page.locator(".ann-row").first.click()
    page.keyboard.press("Delete")
    page.keyboard.press("s")
    page.wait_for_selector("text=back to \"in progress\"")
    assert status(1) == "in_progress", status(1)
    page.screenshot(path=f"{OUT}/r1_reopened.png")
    page.keyboard.press("d")
    page.wait_for_function("location.hash === '#/annotate/2'")
    assert status(1) == "done" and len(api("api/images/1/annotations")) == n_before - 1

    step("2. measured trial on a labelled image -> warning")
    page.goto(f"{BASE}/#/project/1")
    page.click(".tabs button:has-text('Study')"); page.fill("input[placeholder='participant id']", "P02")
    page.select_option("form.inline select", "assisted")
    page.click("text=Start trial")
    page.wait_for_selector("text=Trial P02 · assisted")
    page.goto(f"{BASE}/#/annotate/1")
    page.wait_for_selector("text=already had")
    page.screenshot(path=f"{OUT}/r2_prelabelled.png")

    step("3. End trial with unsaved work -> saved inside the trial")
    n1 = len(api("api/images/1/annotations"))
    page.keyboard.press("b")
    box = page.locator("canvas").first.bounding_box()
    x0, y0 = box["x"] + box["width"] * 0.30, box["y"] + box["height"] * 0.30
    page.mouse.move(x0, y0)
    page.mouse.down()
    page.mouse.move(x0 + 80, y0 + 60, steps=8)
    page.mouse.up()
    page.wait_for_selector(".save-state.unsaved")
    page.click("button:has-text('End trial')")
    page.wait_for_selector("text=Free labelling")
    assert len(api("api/images/1/annotations")) == n1 + 1
    con = sqlite3.connect(DB)
    trial_id = con.execute("SELECT id FROM trials WHERE participant = 'P02'").fetchone()[0]
    kinds = [r[0] for r in con.execute("SELECT kind FROM events WHERE trial_id = ? ORDER BY ts, id", (trial_id,))]
    assert "save" in kinds and kinds.index("save") < kinds.index("trial_end"), kinds
    assert "prelabelled_warning" in kinds
    assert status(1) == "in_progress"          # changed after Done -> needs review again
    page.goto(f"{BASE}/#/annotate/1")
    page.wait_for_selector(".ann-row")
    page.keyboard.press("d")
    page.wait_for_function("location.hash === '#/annotate/2'")

    step("4. yolo-seg export with a 1-pixel mask")
    im = api("api/images/1")
    anns = api("api/images/1/annotations")
    tiny = np.zeros((im["height"], im["width"]), np.uint8, order="F")
    tiny[100, 100] = 1
    rle = mask_utils.encode(np.asfortranarray(tiny))
    rle["counts"] = rle["counts"].decode()
    keep = [{k: a[k] for k in ("uid", "class_id", "kind", "x", "y", "w", "h", "polygon", "rle", "origin",
                              "suggestion_uid", "edited") if k in a and a[k] is not None} for a in anns]
    keep.append({"uid": "tinymask0001", "class_id": anns[0]["class_id"], "kind": "mask", "rle": rle})
    api("api/images/1/annotations", "PUT", {"annotations": keep})
    api("api/images/1/status", "PUT", {"status": "done"})
    page.goto(f"{BASE}/#/project/1")
    page.click(".tabs button:has-text('Export')"); page.select_option("select[aria-label='Export format']", "yolo-seg")
    page.click("text=Download .zip")
    page.wait_for_selector("text=only have a box")
    page.click("text=Export without the box-only objects")
    page.wait_for_selector("text=too small or too thin")
    page.screenshot(path=f"{OUT}/r4_unconvertible.png")
    assert page.locator(".decision a").count() >= 1
    with page.expect_download() as dl:
        page.click("text=Export without these objects")
    data = open(dl.value.path(), "rb").read()
    rep = json.loads(zipfile.ZipFile(io.BytesIO(data)).read("export_report.json"))
    assert [o["uid"] for o in rep["unconvertible_skipped"]] == ["tinymask0001"], rep
    assert rep["box_only_skipped"]
    b.close()

print("browser errors:", errors or "none")
print("dialogs:", dialogs)
print("ALL CHECKS PASSED" if not errors else "CHECK ERRORS ABOVE")
