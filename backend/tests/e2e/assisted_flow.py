"""Browser end-to-end test (Playwright + Chrome), not part of the pytest run.

Setup: synthetic dataset (tests/synthetic.py) -> make_splits -> import the val
file with --only-split test into a fresh DATA_DIR (project 1), backend with a
SAM checkpoint on :8000, `npm run dev` on :5173. Then: python tests/e2e/assisted_flow.py

End-to-end: assisted trial with real SAM, manual trial, navigation guard, export decision."""
import json
import sqlite3
import sys
import urllib.request

from playwright.sync_api import sync_playwright

import os
BASE = os.environ.get("E2E_BASE", "http://localhost:5173")
OUT = os.environ.get("E2E_OUT", "e2e_out")
errors, dialogs = [], []
W, H = 480, 270


def api(path):
    return json.load(urllib.request.urlopen(os.environ.get("E2E_API", "http://localhost:8000") + path))


def screen_mapper(page):
    box = page.locator("canvas").first.bounding_box()
    s = min(box["width"] / W, box["height"] / H) * 0.97
    ox = box["x"] + (box["width"] - W * s) / 2
    oy = box["y"] + (box["height"] - H * s) / 2
    return lambda x, y: (ox + x * s, oy + y * s)


def step(msg):
    print("--", msg, flush=True)


with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ.get("CHROME", "/usr/bin/google-chrome"), args=["--no-sandbox"])
    page = b.new_page(viewport={"width": 1500, "height": 900}, accept_downloads=True)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: m.type == "error" and "409" not in m.text and errors.append(m.text))
    page.on("dialog", lambda d: (dialogs.append(d.message), d.accept()))

    step("start assisted trial")
    page.goto(f"{BASE}/#/project/1")
    page.click(".tabs button:has-text('Study')"); page.fill("input[placeholder='participant id']", "P01")
    page.select_option("form.inline select", "assisted")
    page.click("text=Start trial")
    page.wait_for_selector("text=Trial P01 · assisted")

    step("open first image, wait for model")
    page.click("text=Continue annotating")
    page.wait_for_selector("canvas")
    page.wait_for_selector("text=Model ready", timeout=120000)
    S = screen_mapper(page)
    shift = 15  # vid_000004 frame 3

    step("SAM: click the bag, accept as trash_bag")
    page.keyboard.press("1")
    page.mouse.click(*S(130 + shift, 140))
    page.wait_for_selector(".review-card", timeout=120000)
    page.screenshot(path=f"{OUT}/1_suggestion.png")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelectorAll('.ann-row').length === 1")

    step("SAM: net with a negative-click refinement, accept as trash_net")
    page.keyboard.press("3")
    page.mouse.click(*S(390 + shift // 2 + 32, 200))           # on the ring
    page.wait_for_selector(".review-card", timeout=120000)
    page.mouse.click(*S(390 + shift // 2, 200), button="right")  # hole is not net
    page.wait_for_timeout(300)
    page.wait_for_selector("text=Drawing the outline", state="detached", timeout=120000)
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelectorAll('.ann-row').length === 2")

    step("manual box for the bottle")
    page.keyboard.press("b")
    page.keyboard.press("2")
    page.mouse.move(*S(300 + shift, 60)); page.mouse.down()
    page.mouse.move(*S(320 + shift, 100), steps=4); page.mouse.move(*S(341 + shift, 151), steps=4); page.mouse.up()
    page.wait_for_function("document.querySelectorAll('.ann-row').length === 3")
    page.screenshot(path=f"{OUT}/2_three_objects.png")

    step("SAM suggestion then reject")
    page.keyboard.press("a")
    page.mouse.click(*S(20, 20))
    page.wait_for_selector(".review-card", timeout=120000)
    page.keyboard.press("Escape")
    page.wait_for_selector(".review-card", state="detached")

    step("convert the bag mask to a polygon (lossless)")
    page.locator(".ann-row").nth(0).click()
    page.click("text=Convert to polygon")
    page.wait_for_selector("text=Converted from mask")

    step("guard: click the brand link with unsaved work")
    assert page.locator(".save-state").inner_text() == "Unsaved changes"
    page.click("a.brand")
    page.wait_for_selector("h1:has-text('Projects')")
    saved = api("/api/images/1/annotations")
    kinds = sorted((a["kind"], a["origin"], a["edited"]) for a in saved)
    print("saved after guard:", kinds)
    assert kinds == [("bbox", "manual", False), ("mask", "sam", False), ("polygon", "sam", True)], kinds

    step("pause / resume and mark done")
    page.goto(f"{BASE}/#/annotate/1")
    page.wait_for_selector("text=Model ready", timeout=60000)
    page.click("button:has-text('Pause')")
    page.wait_for_selector("text=The clock is stopped")
    page.click(".paused-overlay button:has-text('Resume')")
    page.keyboard.press("d")
    page.wait_for_function("location.hash === '#/annotate/2'")

    step("empty image: Done needs confirmation")
    page.wait_for_selector("text=Model ready", timeout=60000)
    page.keyboard.press("d")
    page.wait_for_function("location.hash === '#/annotate/3'")
    assert any("contains none of the project labels" in d for d in dialogs), dialogs
    assert api("/api/images/2")["empty_confirmed"] is True

    step("end assisted trial, start manual trial: no AI tool")
    page.click("button:has-text('End trial')")
    page.wait_for_selector("text=Free labelling")
    page.goto(f"{BASE}/#/project/1")
    page.click(".tabs button:has-text('Study')"); page.fill("input[placeholder='participant id']", "P01")
    page.select_option("form.inline select", "manual")
    page.click("text=Start trial")
    page.wait_for_selector("text=Trial P01 · manual")
    page.goto(f"{BASE}/#/annotate/3")
    page.wait_for_selector("canvas")
    assert page.locator("button[aria-label='AI outline']").count() == 0
    assert page.locator(".ai-panel").count() == 0
    S = screen_mapper(page)
    shift3 = 31
    page.keyboard.press("p")
    page.keyboard.press("1")
    for x, y in [(75, 140), (130, 100), (190, 125), (185, 165), (110, 180)]:
        page.mouse.click(*S(x + shift3 - 5, y))
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelectorAll('.ann-row').length === 1")
    page.keyboard.press("d")
    page.wait_for_function("location.hash === '#/annotate/4'")
    page.click("button:has-text('End trial')")

    step("export yolo-seg: decision needed for box-only objects")
    page.goto(f"{BASE}/#/project/1")
    page.click(".tabs button:has-text('Export')"); page.select_option("select[aria-label='Export format']", "yolo-seg")
    page.click("text=Download .zip")
    page.wait_for_selector("text=only have a box")
    with page.expect_download() as dl:
        page.click("text=Export without the box-only objects")
    dl.value.save_as(f"{OUT}/export_yoloseg.zip")
    page.screenshot(path=f"{OUT}/3_project.png")
    b.close()

con = sqlite3.connect(os.environ.get("E2E_DB", f"{OUT}/data/annotator.db"))
print("suggestions:", con.execute("select status, count(*) from suggestions group by status").fetchall())
print("events:", con.execute("select kind, count(*) from events group by kind order by kind").fetchall())
print("trials:", con.execute("select participant, mode, ended_at is not null from trials").fetchall())
print("browser errors:", errors or "none")
print("dialogs:", dialogs)
