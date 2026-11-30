"""Browser end-to-end test of the object finder (Grounding DINO) + SAM workflow.
Not part of the pytest run. Works with the real model or with the tiny random
test model (then the boxes are meaningless, but every step runs):

    DETECTOR_DIR=... SAM_CHECKPOINT=... python run.py --port 8768
    E2E_BASE=http://localhost:8768 E2E_DB=.../annotator.db E2E_PHOTOS=/tmp/gen python tests/e2e/detector_flow.py
"""
import os
import sqlite3

from playwright.sync_api import sync_playwright

BASE = os.environ.get("E2E_BASE", "http://localhost:8768")
DB = os.environ["E2E_DB"]
PHOTOS = os.environ["E2E_PHOTOS"]
OUT = os.environ.get("E2E_OUT", "e2e_out")
errors = []


def step(msg):
    print("--", msg, flush=True)


def q(sql, *a):
    return sqlite3.connect(DB).execute(sql, a).fetchall()


with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ.get("CHROME", "/usr/bin/google-chrome"), args=["--no-sandbox"])
    page = b.new_page(viewport={"width": 1500, "height": 950})
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: m.type == "error" and errors.append(m.text))
    page.on("dialog", lambda d: d.accept())

    step("project with own labels, one photo")
    page.goto(f"{BASE}/#/")
    page.click("button:has-text('New project') >> nth=0"); page.fill("input[placeholder^='e.g. Shop products']", "Finder test")
    page.fill("input[placeholder='e.g. shoe, bag, watch']", "cup, spoon, saucer")
    page.click("text=Create project")
    page.wait_for_selector("h1:has-text('Finder test')")
    page.set_input_files("input[type=file]", [f"{PHOTOS}/coffee.png"])
    page.wait_for_selector("text=Added 1 image")
    page.click("text=Continue annotating")
    page.wait_for_selector("text=Model ready", timeout=120000)
    page.wait_for_selector("button:has-text('Find objects')")

    step("G finds boxes for the project's labels")
    page.click("text=Search options"); page.select_option("select[aria-label='search sensitivity']", "0.2")
    page.keyboard.press("g")
    page.wait_for_selector(".det-list li", timeout=120000)
    n_boxes = page.locator(".det-list li").count()
    labels = set(page.locator(".det-list li span:first-of-type").all_inner_texts())
    assert labels <= {"cup", "spoon", "saucer"}, labels
    page.screenshot(path=f"{OUT}/d1_boxes.png")
    rows = q("SELECT status, class_id FROM detections")
    assert len(rows) == n_boxes and all(r[0] == "pending" for r in rows)

    step("N outlines the best box with SAM, Enter accepts it with the box's label")
    first_label = page.locator(".det-list li span:first-of-type").first.inner_text()
    page.keyboard.press("n")
    page.wait_for_selector(".review-card", timeout=120000)
    assert page.locator(".det-list li.active").count() == 1
    page.wait_for_selector(f"button:has-text('Accept as {first_label}')")
    page.screenshot(path=f"{OUT}/d2_outline.png")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelectorAll('.ann-row').length === 1")
    assert page.locator(".det-list li").count() == n_boxes - 1
    page.keyboard.press("s")
    page.wait_for_selector(".save-state.saved")
    acc = q("SELECT d.status, d.annotation_uid, a.uid, a.origin, c.name FROM detections d "
            "JOIN annotations a ON a.uid = d.annotation_uid JOIN classes c ON c.id = a.class_id")
    assert len(acc) == 1 and acc[0][0] == "accepted" and acc[0][3] == "sam" and acc[0][4] == first_label, acc

    if n_boxes > 2:
        step("Esc on an outlined box rejects it; × dismisses another")
        page.keyboard.press("n")
        page.wait_for_selector(".review-card", timeout=120000)
        page.keyboard.press("Escape")
        page.wait_for_function(f"document.querySelectorAll('.det-list li').length === {n_boxes - 2}")
        page.locator(".det-list li button.link").first.click()
        page.wait_for_function(f"document.querySelectorAll('.det-list li').length === {n_boxes - 3}")
        st = dict(q("SELECT status, COUNT(*) FROM detections GROUP BY status"))
        assert st.get("rejected") == 2 and st.get("accepted") == 1, st

    step("events: detection waiting is logged")
    kinds = [r[0] for r in q("SELECT kind FROM events ORDER BY id")]
    assert "detect_request" in kinds and "detect_response" in kinds, kinds

    step("manual trial: no AI panel, server refuses")
    pid = q("SELECT id FROM projects WHERE name = 'Finder test'")[0][0]
    page.goto(f"{BASE}/#/project/{pid}")
    page.click(".tabs button:has-text('Study')"); page.fill("input[placeholder='participant id']", "P09")
    page.select_option("form.inline select", "manual")
    page.click("text=Start trial")
    page.wait_for_selector("text=Trial P09 · manual")
    page.click("text=Continue annotating")
    page.wait_for_selector(".ann-row")
    assert page.locator("button:has-text('Find objects')").count() == 0
    page.keyboard.press("g")
    page.wait_for_timeout(500)
    assert len(q("SELECT 1 FROM events WHERE kind = 'detect_request'")) == 1   # still only the earlier one
    page.click("button:has-text('End trial')")
    page.wait_for_selector("text=Free labelling")
    b.close()

print("browser errors:", errors or "none")
print("ALL CHECKS PASSED" if not errors else "CHECK ERRORS ABOVE")
