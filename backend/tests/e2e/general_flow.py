"""Browser end-to-end test of general-purpose use (Playwright + Chrome, real SAM).

A project is created from scratch in the UI with the user's own labels, ordinary
photos are uploaded (incl. a phone photo with an EXIF rotation tag), labels are
renamed / deleted / merged, SAM outlines objects after a click and a box, and the
result is exported as COCO. Not part of the pytest run.

    E2E_BASE=http://localhost:8766 E2E_PHOTOS=/folder/with/photos python tests/e2e/general_flow.py

E2E_PHOTOS must contain coffee.png (600x400, cup on a saucer with a spoon) and
IMG_coffee_phone.jpg (the same photo stored sideways with EXIF orientation 6).
"""
import io
import json
import os
import zipfile

from playwright.sync_api import sync_playwright

BASE = os.environ.get("E2E_BASE", "http://localhost:8766")
PHOTOS = os.environ["E2E_PHOTOS"]
OUT = os.environ.get("E2E_OUT", "e2e_out")
errors = []


def step(msg):
    print("--", msg, flush=True)


with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ.get("CHROME", "/usr/bin/google-chrome"), args=["--no-sandbox"])
    page = b.new_page(viewport={"width": 1500, "height": 900}, accept_downloads=True)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: m.type == "error" and "409" not in m.text and errors.append(m.text))
    page.on("dialog", lambda d: d.accept())

    step("create a project from scratch with own labels")
    page.goto(f"{BASE}/#/")
    page.wait_for_selector("text=New project")
    page.screenshot(path=f"{OUT}/g0_projects.png")
    page.click("button:has-text('New project') >> nth=0"); page.fill("input[placeholder^='e.g. Shop products']", "Café products")
    page.fill("input[placeholder='e.g. shoe, bag, watch']", "cup, spoonn, saucer, Cup, table")
    page.click("text=Create project")
    page.wait_for_selector("h1:has-text('Café products')")
    page.click(".tabs button:has-text('Labels')")
    chips = page.locator(".chip").all_inner_texts()
    assert [c.split("· ")[-1] for c in chips] == ["cup", "spoonn", "saucer", "table"], chips  # 'Cup' = duplicate

    step("upload ordinary photos, one stored sideways by a phone")
    page.set_input_files("input[type=file]", [f"{PHOTOS}/coffee.png", f"{PHOTOS}/IMG_coffee_phone.jpg"])
    page.wait_for_selector("text=Added 2 images")

    step("manage labels: rename, refuse duplicate, delete unused")
    page.click(".tabs button:has-text('Labels')"); page.click("text=Rename / delete")
    row = page.locator(".label-row").nth(1)
    row.locator("input").fill("spoon")
    row.locator("button:has-text('Rename')").click()
    page.wait_for_selector("text=Renamed \"spoonn\" to \"spoon\"")
    row = page.locator(".label-row").nth(3)
    row.locator("input").fill("CUP")
    row.locator("button:has-text('Rename')").click()
    page.wait_for_selector("text=already exists")
    page.locator(".label-row").nth(3).locator("input").fill("table")
    page.locator(".label-row").nth(3).locator("button:has-text('Delete')").click()   # unused -> deleted
    page.wait_for_function("document.querySelectorAll('.label-row').length === 3")
    page.screenshot(path=f"{OUT}/g1_labels.png")
    page.click("text=Done managing")

    step("label with SAM: click the cup, box the spoon")
    page.click("text=Continue annotating")
    page.wait_for_selector("text=Model ready", timeout=120000)
    page.wait_for_timeout(600)
    canvas = page.locator("canvas").first
    box = canvas.bounding_box()
    im = page.evaluate("fetch('api/images/' + location.hash.split('/').pop()).then(r => r.json())")
    scale = min(box["width"] / im["width"], box["height"] / im["height"]) * 0.97   # fit leaves a 3 % margin
    ox = box["x"] + (box["width"] - im["width"] * scale) / 2
    oy = box["y"] + (box["height"] - im["height"] * scale) / 2
    to_screen = lambda x, y: (ox + x * scale, oy + y * scale)  # noqa: E731

    def accept_as(label_index):
        page.wait_for_selector(".review-card")
        page.keyboard.press(str(label_index))
        page.keyboard.press("Enter")

    page.mouse.click(*to_screen(290, 80))
    page.wait_for_selector(".review-card")
    page.mouse.click(*to_screen(228, 268))              # second click adds the handle
    page.wait_for_timeout(300)
    accept_as(1)
    x0, y0 = to_screen(325, 65)
    x1, y1 = to_screen(425, 328)
    page.mouse.move(x0, y0)
    page.mouse.down()
    page.mouse.move(x1, y1, steps=10)
    page.mouse.up()
    accept_as(2)
    page.wait_for_function("document.querySelectorAll('.ann-row').length === 2")
    page.screenshot(path=f"{OUT}/g2_sam.png")
    page.keyboard.press("d")
    page.wait_for_function("!location.hash.endsWith('/1')")

    step("phone photo is shown upright with the stored size")
    im2 = page.evaluate("fetch('api/images/' + location.hash.split('/').pop()).then(r => r.json())")
    assert (im2["width"], im2["height"]) == (600, 400), im2
    page.wait_for_selector("text=Model ready")
    page.wait_for_timeout(500)
    page.screenshot(path=f"{OUT}/g3_phone_photo.png")

    step("merge a used label into another, then export COCO")
    page.goto(f"{BASE}/#/project/{im['project_id']}")
    page.click(".tabs button:has-text('Labels')"); page.click("text=Rename / delete")
    page.locator(".label-row").nth(1).locator("button:has-text('Delete')").click()      # spoon: used
    page.wait_for_selector("text=cannot")
    page.select_option(".decision select", label="saucer")
    page.click("text=Move and delete")
    page.wait_for_function("document.querySelectorAll('.label-row').length === 2")
    with page.expect_download() as dl:
        page.click(".tabs button:has-text('Export')"); page.select_option("select[aria-label='Export format']", "coco")
        page.click("text=Download .zip")
    zf = zipfile.ZipFile(io.BytesIO(open(dl.value.path(), "rb").read()))
    coco = json.loads(zf.read("annotations/unsplit.json"))
    names = {c["id"]: c["name"] for c in coco["categories"]}
    assert sorted(names.values()) == ["cup", "saucer"], names
    assert sorted(names[a["category_id"]] for a in coco["annotations"]) == ["cup", "saucer"]
    assert coco["images"][0]["file_name"] == "coffee.png"
    page.screenshot(path=f"{OUT}/g4_project.png")
    b.close()

print("browser errors:", errors or "none")
print("ALL CHECKS PASSED" if not errors else "CHECK ERRORS ABOVE")
