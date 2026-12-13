import os
import numpy as np
import pytest


@pytest.mark.skipif(not os.environ.get("METRICS_GPU"), reason="requires pinned weights and GPU")
def test_models():
    from models import Models
    images = np.zeros((2,512,512,3), np.uint8)
    images[1,256:] = 255
    labels, depth, quality = Models()(list(images))
    assert labels.shape == depth.shape == (2,512,512)
    assert labels.min() >= 0 and labels.max() < 150
    assert np.isfinite(depth).all() and depth.std() > 0
    assert quality.shape == (2,) and np.all(np.isfinite(quality)) and quality[1] != quality[0]


@pytest.mark.parametrize("offset,want", [(0,1), (5,1), (6,0)])
def test_boundary_tolerance(offset, want):
    from scores import boundaries
    a = np.zeros((80,80), np.uint8)
    b = a.copy()
    a[:, :40] = 4
    b[:, :40+offset] = 4
    result = boundaries(a, b, np.ones_like(a, bool))
    assert result["window_f1"] == result["bf1"] == want
    assert result["floor_f1"] is None


def test_visibility():
    from scores import boundaries
    a = np.zeros((80,80), np.uint8)
    b = a.copy()
    a[:, :40] = 1
    b[:, :40] = 5
    hidden = boundaries(a, a, a == 0)
    assert hidden["floor_status"] == "hidden" and hidden["floor_f1"] is None
    r = boundaries(a,b, np.ones_like(a, bool))
    assert r["floor_status"] == "missing" and r["floor_f1"] == 0
    assert r["door_status"] == "extra" and r["door_f1"] == 0
    wall = np.full_like(a, 2)
    assert boundaries(wall, wall, a == 0)["wall_status"] == "absent"


def test_depth():
    from scores import depth_fit
    z = np.linspace(1,5,128**2).reshape(128,128)
    mask = np.ones_like(z, bool)
    pred = (1/z + .3)*2
    exact = depth_fit(z, pred, mask)
    assert exact["absrel"] < 1e-6 and exact["depth_coverage"] == 1
    assert exact["fit_n"] + exact["eval_n"] == z.size
    pred[30:70, 30:70] *= 1.5
    noisy = depth_fit(z, pred, mask)
    assert noisy["absrel"] > .03 and abs(noisy["scale"]-.5) < .02
    assert depth_fit(z, -1/z, mask)["absrel"] is None
    assert depth_fit(z, pred*0, mask)["depth_coverage"] == 0
    pred[70:] = np.nan
    assert depth_fit(z, pred, mask)["depth_coverage"] < .6


def test_copy():
    from scores import furniture
    bed = np.full((80,80), 3, np.uint8)
    bed[40:60,10:65] = 7
    assert not furniture(bed, "Bedroom", 0)["furnished"]
    assert furniture(bed, "Bedroom", .15)["furnished"]
    assert not furniture(bed, "LivingRoom", .15)["furnished"]


def scene():
    camera = dict(eye=[0,1.5,0], camera_to_world=np.diag([1,-1,-1]), fx=256, cx=256, cy=256)
    frame = dict(camera=camera, openings=[])
    record = dict(floor_y_m=0, floor_xz_m=[[-5,-6],[5,-6],[5,1],[-5,1]], frames=[frame])
    seg = np.full((512,512), 3, "u1")
    seg[:300] = 0
    seg[260:385,160:353] = 7
    return record, seg


def test_support():
    from supports import measure
    record, seg = scene()
    context = dict(floor_recall=.9, wall_recall=.9, floor_visible_px=110, wall_visible_px=110)
    obj, = measure(seg, record, 0, context, {})
    assert obj["status"] == "ok" and obj["inside"]
    assert obj["span_m"] == pytest.approx(2.25, abs=.08)
    assert obj["sensitivity_m"] < .15
    assert measure(seg, record, 0, context | dict(floor_recall=.1), {})[0]["status"] == "camera"
    seg[385:,160:353] = 7
    assert measure(seg, record, 0, context, {})[0]["status"] == "cropped"


def test_matched_reference():
    from supports import measure
    record, seg = scene()
    context = dict(floor_recall=.9, wall_recall=.9, floor_visible_px=110, wall_visible_px=110)
    record["boxes"] = [dict(instance=1, category="Double Bed", size_m=[2.,1.,1.7], local_to_world=np.eye(4))]
    masks = (seg==7).astype(np.uint16)
    obj, = measure(seg, record, 0, context, {}, masks)
    assert obj["gt_instance"] == 1 and obj["gt_span_m"] == pytest.approx(2)
    assert obj["rel_error"] == pytest.approx(.125, abs=.05)
    assert "gt_instance" not in measure(seg, record, 0, context, {})[0]


def test_common_and_copy(tmp_path):
    from evaluate import evaluate_group
    record, seg = scene()
    layout = np.where(seg == 3, 1, 2).astype("u1")
    x = np.zeros((512,512,3),"u1")
    z = np.linspace(1,5,512*512).reshape(512,512)
    data = dict(id="synthetic", house_id="a", view=0, room_type="Bedroom")
    outputs = {"A":(x, seg, 1/z, 1.), "B":(x+100, np.full_like(seg, 3), 1/z, 2.)}
    rows, objects = evaluate_group(data, 17, record, layout, z, x, outputs, tmp_path, {})
    a,b = rows
    assert a["copy"] and not a["furnished"] and not b["copy"]
    assert a["common_visible"] == b["common_visible"] < b["visible"]
    assert b["common_absrel"] < 1e-6 and b["quality"] == 2.
    assert "mask_iou_y" not in b and objects[0]["id"] == "synthetic"
    assert (tmp_path/"diagnostics/synthetic/17/A.png").is_file()


def test_control_depth():
    from evaluate import controls
    z = np.linspace(1,5,512*512).reshape(512,512)
    a,b = controls(z)
    assert a["absrel"] < 1e-6 and b["absrel"] == pytest.approx(.125, abs=.015)


def test_train_reference():
    from evaluate import reference_ranges
    record, seg = scene()
    record["boxes"] = [dict(category="Double Bed", size_m=[2.5,1.3,1.5])]
    ranges = reference_ranges([record])
    assert ranges["bed"] == pytest.approx([1.5,np.hypot(2.5,1.5)])


@pytest.mark.skipif(not os.environ.get("METRICS_GPU"), reason="requires pinned weights and GPU")
def test_cli_synthetic(monkeypatch, tmp_path):
    import json
    import sys
    import cv2
    import evaluate
    root = tmp_path/"train"
    root.mkdir()
    record, seg = scene()
    record["frames"][0]["camera"]["camera_to_world"] = record["frames"][0]["camera"]["camera_to_world"].tolist()
    record["boxes"] = [dict(instance=1,category="Double Bed",size_m=[2.,1.,1.7],local_to_world=np.eye(4).tolist())]
    (root/"record.json").write_text(json.dumps(record))
    row = dict(id="synthetic",house_id="one",room_type="Bedroom",view=0,geometry="train/record.json")
    x = np.zeros((512,512,3),"u1")
    x[300:] = 185
    y = x.copy()
    y[seg==7] = [40,110,220]
    images = dict(x=x,y=y,layout_x=np.where(seg==3,1,2).astype("u1"),
                  depth_x=np.linspace(1000,5000,512**2).reshape(512,512).astype("u2"),
                  instances_y=(seg==7).astype("u2"), mask_y=(seg==7).astype("u1")*255)
    for name,value in images.items():
        row[name] = "train/"+name+".png"
        assert cv2.imwrite(str(tmp_path/row[name]),value)
    for key in ("ROOT","SYS","RUN","OUTPUT"):
        monkeypatch.setattr(evaluate,key,tmp_path)
    (tmp_path/"calibration.jsonl").write_text(json.dumps(row))
    monkeypatch.setattr(sys,"argv",["evaluate.py","calibration"])
    evaluate.main()
    rows = [json.loads(s) for s in (tmp_path/"calibration/rows.jsonl").read_text().splitlines()]
    assert len(rows)==8 and rows[0]["copy"] and rows[1]["mask_iou_y"] is not None
    assert (tmp_path/"calibration"/rows[1]["diagnostics"]).exists()
    panel = cv2.imread(str(tmp_path/"calibration"/rows[1]["diagnostics"]))
    assert panel.shape == (512,2048,3)
    for k in ("y","mask_y","instances_y"):
        del row[k]
    (tmp_path/"validation.jsonl").write_text(json.dumps(row))
    folder = tmp_path/"sample/synthetic/17"
    folder.mkdir(parents=True)
    for name,image in [("A",x),("B",y),("C",x),("D",y)]:
        assert cv2.imwrite(str(folder/(name+".png")),image)
    monkeypatch.setattr(sys,"argv",["evaluate.py","sample","--modes","A","B","C","D"])
    evaluate.main()
    results = [json.loads(s) for s in (tmp_path/"sample/rows.jsonl").read_text().splitlines()]
    assert len(results)==4 and all("mask_iou_y" not in r and r["seed"]==17 for r in results)


def test_error_panel():
    from evaluate import error_map
    z = np.full((2,2), 4.)
    inv = np.array([[.25,.25],[.125,-.5]])
    valid = np.array([[True,False],[True,True]])
    image = error_map(z,inv,valid,dict(scale=1.,shift=0.))
    assert image[0,0,0] > image[0,0,2]
    assert image[1,0,2] > image[1,0,0]
    assert not image[0,1].any() and not image[1,1].any()
    assert not error_map(z,inv,valid,dict(scale=None,shift=None)).any()


def test_wait(tmp_path):
    from evaluate import wait_images
    with pytest.raises(TimeoutError):
        wait_images(tmp_path,["A"],0)
    (tmp_path/"A.png").touch()
    wait_images(tmp_path,["A"],0)
