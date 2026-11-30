"""General-purpose use: any images, user-defined labels and label management."""
import io
import json
import zipfile

import cv2
import numpy as np
import pytest
from PIL import Image

from app import masks as M
from tests.test_api import box, client, put, uid  # noqa: F401  (fixture)


def jpeg(arr, **save):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", **save)
    return buf.getvalue()


def upload(client, pid, name, data):
    return client.post(f"/api/projects/{pid}/images", files=[("files", (name, data, "application/octet-stream"))]).json()


def stored_pixels(client, iid):
    r = client.get(f"/api/images/{iid}/file")
    return cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)


def new_project(client, name="Shop products", classes=("shoe", "bag", "watch")):
    return client.post("/api/projects", json={"name": name, "classes": list(classes)}).json()


def test_phone_photo_with_exif_rotation(client):
    p = new_project(client)
    a = np.zeros((300, 400, 3), np.uint8)
    a[:, :200] = 255
    im = Image.fromarray(a)
    exif = im.getexif()
    exif[0x0112] = 6                                  # stored landscape, shown portrait
    res = upload(client, p["id"], "IMG_0001.jpg", jpeg(a, exif=exif.tobytes()))
    added = res["added"][0]
    assert (added["width"], added["height"]) == (300, 400) and "rotated" in added["notes"][0]
    px = stored_pixels(client, added["id"])
    assert px.shape[:2] == (400, 300)                 # what the model reads = the stored size
    assert px[:200].mean() > 200 and px[200:].mean() < 50   # white half is now on top (upright)
    m = np.zeros((400, 300), bool)
    m[10:50, 10:50] = True                             # a mask of the displayed size is accepted
    put(client, added["id"], [{"uid": uid(), "class_id": p["classes"][0]["id"], "kind": "mask", "rle": M.encode(m)}])


def test_plain_files_are_stored_unchanged(client):
    p = new_project(client)
    data = jpeg(np.full((50, 60, 3), 90, np.uint8))
    res = upload(client, p["id"], "plain.jpg", data)
    assert res["added"][0]["notes"] == []
    assert client.get(f"/api/images/{res['added'][0]['id']}/file").content == data


@pytest.mark.parametrize("kind", ["tiff16", "rgba", "cmyk", "palette", "webp", "gray"])
def test_other_image_kinds(client, kind):
    p = new_project(client, "Mixed", ["thing"])
    buf, name = io.BytesIO(), f"x_{kind}"
    if kind == "tiff16":                               # 12-bit data in a 16-bit file (microscopy, medical)
        a = np.zeros((40, 50), np.uint16)
        a[:, 25:] = 4000
        Image.fromarray(a).save(buf, format="TIFF")
        name += ".tif"
    elif kind == "rgba":                               # product photo with a transparent background
        a = np.zeros((40, 50, 4), np.uint8)
        a[10:30, 10:30] = (200, 0, 0, 255)
        Image.fromarray(a, "RGBA").save(buf, format="PNG")
        name += ".png"
    elif kind == "cmyk":
        Image.new("CMYK", (50, 40), (0, 255, 255, 0)).save(buf, format="JPEG")
        name += ".jpg"
    elif kind == "palette":
        Image.new("RGB", (50, 40), (10, 200, 10)).convert("P").save(buf, format="PNG")
        name += ".png"
    elif kind == "webp":
        Image.new("RGB", (50, 40), (10, 20, 200)).save(buf, format="WEBP", lossless=True)
        name += ".webp"
    else:
        Image.new("L", (50, 40), 128).save(buf, format="PNG")
        name += ".png"
    res = upload(client, p["id"], name, buf.getvalue())
    assert not res["errors"], res
    added = res["added"][0]
    px = stored_pixels(client, added["id"])
    assert px.shape[:2] == (added["height"], added["width"]) == (40, 50)
    if kind == "tiff16":
        assert px[:, :25].max() < 5 and px[:, 30:].min() > 250   # visible, not almost black
    if kind == "rgba":
        assert tuple(px[0, 0]) == (255, 255, 255)                # transparent -> white for the model too
        assert px[20, 20, 2] > 190 and px[20, 20, 0] < 10      # red object kept (BGR)
    if kind == "cmyk":
        assert px[20, 20, 2] > 200 and px[20, 20, 1] < 60       # converted to RGB red


def test_export_names_match_converted_content(client):
    p = new_project(client, "Microscopy", ["cell"])
    buf = io.BytesIO()
    Image.fromarray(np.full((30, 40), 1000, np.uint16)).save(buf, format="TIFF")
    iid = upload(client, p["id"], "slide01.tif", buf.getvalue())["added"][0]["id"]
    put(client, iid, [box(p["classes"][0]["id"], x=1, y=1, w=5, h=5)])
    client.put(f"/api/images/{iid}/status", json={"status": "done"})
    zf = zipfile.ZipFile(io.BytesIO(client.get(f"/api/projects/{p['id']}/export?format=coco").content))
    coco = json.loads(zf.read("annotations/unsplit.json"))
    assert coco["images"][0]["file_name"] == "slide01.png" and coco["images"][0]["uploaded_as"] == "slide01.tif"
    assert zf.read("images/unsplit/slide01.png")[:4] == b"\x89PNG"
    assert coco["categories"][0]["name"] == "cell"


def test_unsupported_and_broken_files_are_reported(client):
    p = new_project(client)
    res = upload(client, p["id"], "photo.heic", b"....")
    assert res["added"] == [] and "unsupported file type" in res["errors"][0]
    res = upload(client, p["id"], "broken.jpg", b"not an image")
    assert res["added"] == [] and "not a readable image" in res["errors"][0]


# ------------------------------------------------------------------ labels

def test_projects_have_independent_user_labels(client):
    a = new_project(client, "Garden", ["flower", "leaf", "pot"])
    b = new_project(client, "Shop", ["shoe", "bag"])
    assert [c["name"] for c in a["classes"]] == ["flower", "leaf", "pot"]
    assert [c["name"] for c in b["classes"]] == ["shoe", "bag"]
    r = client.post(f"/api/projects/{a['id']}/classes", json={"name": "bee"})
    assert r.status_code in (200, 201)
    names = [c["name"] for c in client.get(f"/api/projects/{a['id']}").json()["classes"]]
    assert names == ["flower", "leaf", "pot", "bee"]
    assert [c["name"] for c in client.get(f"/api/projects/{b['id']}").json()["classes"]] == ["shoe", "bag"]


def _setup_labelled(client):
    p = new_project(client, "Shop", ["bottel", "bag", "watch"])
    iid = upload(client, p["id"], "a.jpg", jpeg(np.full((100, 200, 3), 120, np.uint8)))["added"][0]["id"]
    c = {x["name"]: x["id"] for x in p["classes"]}
    return p, iid, c


def test_rename_label_keeps_annotations(client):
    p, iid, c = _setup_labelled(client)
    put(client, iid, [box(c["bottel"])])
    client.put(f"/api/images/{iid}/status", json={"status": "done"})
    r = client.patch(f"/api/classes/{c['bottel']}", json={"name": "bottle"})
    assert r.status_code == 200 and r.json()["name"] == "bottle"
    anns = client.get(f"/api/images/{iid}/annotations").json()
    assert anns[0]["class_id"] == c["bottel"]
    assert client.get(f"/api/images/{iid}").json()["status"] == "done"     # a rename is not a re-labelling
    coco = json.loads(zipfile.ZipFile(io.BytesIO(client.get(f"/api/projects/{p['id']}/export?format=coco").content))
                      .read("annotations/unsplit.json"))
    assert [k["name"] for k in coco["categories"]][0] == "bottle"
    assert client.patch(f"/api/classes/{c['bag']}", json={"name": " Bottle "}).status_code == 409  # duplicate
    assert client.patch(f"/api/classes/{c['bag']}", json={"name": "   "}).status_code == 422


def test_delete_unused_label_and_protect_used_one(client):
    p, iid, c = _setup_labelled(client)
    put(client, iid, [box(c["bottel"])])
    client.put(f"/api/images/{iid}/tags", json={"class_ids": [c["bag"]]})
    r = client.delete(f"/api/classes/{c['bottel']}")
    assert r.status_code == 409 and r.json()["annotations"] == 1 and "reassign" in r.json()["detail"]
    r = client.delete(f"/api/classes/{c['bag']}")
    assert r.status_code == 409 and r.json()["image_tags"] == 1
    assert client.delete(f"/api/classes/{c['watch']}").status_code == 200
    names = [x["name"] for x in client.get(f"/api/projects/{p['id']}").json()["classes"]]
    assert names == ["bottel", "bag"]


def test_reassign_then_delete(client):
    p, iid, c = _setup_labelled(client)
    put(client, iid, [box(c["bottel"]), box(c["watch"], x=60)])
    client.put(f"/api/images/{iid}/tags", json={"class_ids": [c["bottel"], c["watch"]]})
    other = new_project(client, "Other", ["x"])
    assert client.delete(f"/api/classes/{c['bottel']}?reassign_to={other['classes'][0]['id']}").status_code == 422
    assert client.delete(f"/api/classes/{c['bottel']}?reassign_to={c['bottel']}").status_code == 422
    r = client.delete(f"/api/classes/{c['bottel']}?reassign_to={c['watch']}")
    assert r.status_code == 200 and r.json()["reassigned_annotations"] == 1
    anns = client.get(f"/api/images/{iid}/annotations").json()
    assert sorted(a["class_id"] for a in anns) == [c["watch"], c["watch"]]
    assert client.get(f"/api/images/{iid}").json()["tags"] == [c["watch"]]
    names = [x["name"] for x in client.get(f"/api/projects/{p['id']}").json()["classes"]]
    assert names == ["bag", "watch"]


def test_delete_image_removes_it_but_protects_study_data(client):
    p, iid, c = _setup_labelled(client)
    put(client, iid, [box(c["bag"])])
    iid2 = upload(client, p["id"], "b.jpg", jpeg(np.full((100, 200, 3), 60, np.uint8)))["added"][0]["id"]
    r = client.delete(f"/api/images/{iid}")
    assert r.status_code == 200 and r.json()["objects_removed"] == 1
    assert client.get(f"/api/images/{iid}").status_code == 404
    assert [im["id"] for im in client.get(f"/api/projects/{p['id']}/images").json()] == [iid2]
    assert client.get(f"/api/projects/{p['id']}").json()["n_annotations"] == 0
    # an image opened inside a study trial keeps its measured data
    t = client.post("/api/trials", json={"uid": "trialdel01", "project_id": p["id"], "participant": "P01",
                                         "mode": "manual"})
    assert t.status_code in (200, 201), t.text
    r = client.post("/api/events", json={"events": [{"uid": "ev-del-001", "trial_uid": "trialdel01", "image_id": iid2,
                                                     "mode": "manual", "kind": "task_start", "ts": 1.0}]})
    assert r.status_code in (200, 201), r.text
    r = client.delete(f"/api/images/{iid2}")
    assert r.status_code == 409 and "study trial" in r.json()["detail"]
    up = upload(client, p["id"], "a.jpg", jpeg(np.full((100, 200, 3), 30, np.uint8)))   # same name can be re-uploaded
    assert len(up["added"]) == 1 and up["added"][0]["id"] > iid2                        # ids are never reused



def test_thumbnails_covers_and_position(client):
    p = new_project(client, "Thumbs", ["x"])
    big = np.zeros((900, 1600, 3), np.uint8)
    big[:, :800] = 200
    ids = [upload(client, p["id"], f"{n}.jpg", jpeg(big))["added"][0]["id"] for n in "abc"]
    r = client.get(f"/api/images/{ids[0]}/thumb")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    t = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    assert t.shape[:2] == (202, 360)                                  # longest side 360, aspect kept
    put(client, ids[2], [box(p["classes"][0]["id"], x=1, y=1, w=5, h=5)])
    client.put(f"/api/images/{ids[2]}/status", json={"status": "done"})
    card = next(x for x in client.get("/api/projects").json() if x["id"] == p["id"])
    assert card["cover_ids"][0] == ids[2] and len(card["cover_ids"]) == 3     # reviewed first
    assert (card["n_images"], card["n_done"], card["n_in_progress"], card["n_classes"]) == (3, 1, 0, 1)
    im = client.get(f"/api/images/{ids[1]}").json()
    assert (im["position"], im["total"]) == (2, 3)
    assert client.delete(f"/api/images/{ids[0]}").status_code == 200


def test_chosen_project_covers(client):
    p = new_project(client, "Covers")
    ids = [upload(client, p["id"], f"c{k}.jpg", jpeg(np.full((20, 30, 3), 40 * k, np.uint8)))["added"][0]["id"]
           for k in range(5)]
    card = lambda: next(x for x in client.get("/api/projects").json() if x["id"] == p["id"])
    assert card()["cover_ids"] == ids[:4]                                   # automatic
    assert client.put(f"/api/projects/{p['id']}/covers", json={"image_ids": [ids[4], ids[1]]}).status_code == 200
    assert card()["cover_ids"] == [ids[4], ids[1]]                          # chosen, in that order
    assert client.get(f"/api/projects/{p['id']}").json()["chosen_cover_ids"] == [ids[4], ids[1]]
    assert client.put(f"/api/projects/{p['id']}/covers", json={"image_ids": ids}).status_code == 422   # max 4
    other = new_project(client, "Other")
    oid = upload(client, other["id"], "o.jpg", jpeg(np.zeros((20, 30, 3), np.uint8)))["added"][0]["id"]
    assert client.put(f"/api/projects/{p['id']}/covers", json={"image_ids": [oid]}).status_code == 422
    client.delete(f"/api/images/{ids[4]}")                                  # a deleted cover disappears
    assert card()["cover_ids"] == [ids[1]]
    client.put(f"/api/projects/{p['id']}/covers", json={"image_ids": []})   # back to automatic
    assert card()["cover_ids"] == ids[:4]


def test_yolo_label_names_with_special_characters(client):
    import yaml
    import zipfile
    labels = ["cup", "red: cup", "yes", "#fragment"]
    p = new_project(client, "Special labels", labels)
    iid = upload(client, p["id"], "a.jpg", jpeg(np.full((40, 60, 3), 90, np.uint8)))["added"][0]["id"]
    put(client, iid, [box(c["id"], x=2 + 10 * k, y=2, w=8, h=8) for k, c in enumerate(p["classes"])])
    client.put(f"/api/images/{iid}/status", json={"status": "done"})
    r = client.get(f"/api/projects/{p['id']}/export", params={"format": "yolo-detect"})
    assert r.status_code == 200
    zf = zipfile.ZipFile(io.BytesIO(r.content))
    names = yaml.safe_load(zf.read("classes.yaml").decode())["names"]
    assert [names[i] for i in range(4)] == labels          # exactly the same text, not True / a comment


def test_semantic_export_label_limit(client):
    many = [f"label {k}" for k in range(255)]
    p = new_project(client, "Many labels", many)
    iid = upload(client, p["id"], "a.jpg", jpeg(np.full((40, 60, 3), 90, np.uint8)))["added"][0]["id"]
    put(client, iid, [box(p["classes"][254]["id"], x=2, y=2, w=8, h=8)])
    client.put(f"/api/images/{iid}/status", json={"status": "done"})
    r = client.get(f"/api/projects/{p['id']}/export", params={"format": "semantic", "box_only": "skip"})
    assert r.status_code == 422 and "254" in r.json()["detail"]
    assert client.get(f"/api/projects/{p['id']}/export", params={"format": "coco"}).status_code == 200
    q = new_project(client, "Few labels", many[:254])        # 254 labels is still fine
    jid = upload(client, q["id"], "b.jpg", jpeg(np.full((40, 60, 3), 90, np.uint8)))["added"][0]["id"]
    put(client, jid, [box(q["classes"][253]["id"], x=2, y=2, w=8, h=8)])
    client.put(f"/api/images/{jid}/status", json={"status": "done"})
    r = client.get(f"/api/projects/{q['id']}/export", params={"format": "semantic", "box_only": "skip"})
    assert r.status_code == 200
