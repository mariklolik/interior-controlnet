import os
import numpy as np
import pytest


@pytest.mark.skipif(not os.environ.get("METRICS_GPU"),reason="requires evaluation GPU")
def test_spatial_predictions():
    from xl_models import Predict
    x = np.zeros((512,512,3),"u1")
    y = x.copy()
    y[180:280,120:300] = 220
    p = Predict()
    a,b = p(x,[x,y])
    assert a.seg.shape == a.z.shape == a.lp.shape == x.shape[:2]
    assert np.abs(a.lp).max() < 1e-5 and b.lp[215,160] > 1e-3
    assert a.z.min()>0 and np.isfinite(a.z).all() and np.isfinite(b.quality)
    assert a.seg.max()<150 and a.quality != b.quality


def test_tiled_scale():
    from xl_scores import metric_depth
    z = np.full((64,64),2.)
    pred = np.full_like(z,4.)
    pred[:16,16:32]=8
    pred[:16,48:64]=0
    d = metric_depth(z,pred,z>0)
    assert d["scale"] == .5 and d["absrel"] == pytest.approx(1/7)
    assert d["depth_coverage"] == .875 and d["depth_missing"] == 256


def test_detection():
    from xl_scores import detect
    x = np.zeros((100,100,3),"u1")
    y = x.copy()
    y[10:20,10:30] = 12
    seg = np.full(x.shape[:2],3,"u1")
    seg[10:20,10:30] = 23
    protected = np.zeros_like(seg,bool)
    assert not detect(x,y,seg,protected,"LivingRoom")["furnished"]
    y[10:20,10:30] = 13
    assert detect(x,y,seg,protected,"LivingDiningRoom")["furnished"]
    assert not detect(x,y,seg,protected,"Bedroom")["furnished"]
    protected[10,12]=1
    assert detect(x,y,seg,protected,"LivingRoom")["protected_overlap"] == 1


def test_seam():
    from xl_scores import seam
    x = np.full((100,100,3),34,"u1")
    y = x.copy()
    m = np.zeros((100,100),bool)
    m[30:70,30:70]=1
    y[m] = 134
    assert seam(x,y,m)==pytest.approx(100/255)
    assert seam(x,x,m)==0


def test_perturbation():
    from xl_cache import perturb
    x = np.arange(512*512*3,dtype="u1").reshape(512,512,3)
    y = x+2
    inputs = perturb(x,y)
    assert np.array_equal(inputs["Xdx5"][:,5:],x[:,:-5])
    assert inputs["block"][360,250].tolist() == [45,48,54]
    assert np.array_equal(inputs["X"],x) and np.array_equal(inputs["Y"],y)


def test_common_mask_and_window():
    from xl_scores import background
    from types import SimpleNamespace
    seg = np.full((100,100),0,"u1")
    seg[20:40,30:60] = 8
    mask = seg==8
    output = SimpleNamespace(seg=seg*0,z=None,lp=mask.astype(float))
    r = background(seg,output,None,~np.zeros_like(mask),mask)
    assert r["window_status"]=="missing" and r["window_f1"]==0 and r["inside_lpips"]==1
    assert r["absrel"] is None and r["lpips"]==.06
    assert "scale" not in r and r["depth_scale"] is None
    assert background(seg,output,None,~mask,mask)["window_status"]=="hidden"


def test_reliable():
    from xl_scores import passed
    row = dict(furnished=1,protected_overlap=0,bf1=.45,absrel=.08)
    assert not passed(row,{"bf1":True,"absrel":True})
    assert passed(row,{"bf1":False,"absrel":True})
    assert not passed(row|dict(protected_overlap=1),{"bf1":False,"absrel":False})


def test_geometry_projection():
    from xl_dimensions import height
    camera = dict(eye=[0,1.5,0],camera_to_world=np.diag([1,-1,-1]),fx=256,cx=256,cy=256)
    value = height(np.array([0,-3]),np.array([256,320]),camera,0)
    assert value==pytest.approx(.75)


def test_freeze():
    from xl_calibrate import reliable
    rows = [dict(mode="X",bf1=1.,absrel=.02),dict(mode="Y",bf1=.8,absrel=.07)]
    assert reliable(rows)=={"bf1":False,"absrel":True}
    rows[1]["absrel"]=None
    assert not reliable(rows)["absrel"]


def test_refused(tmp_path):
    from xl import Evaluator
    task = dict(id="refused",mode="A",house_id="one",repeat=0,seed=1,status="refusal",split="validation")
    evaluator = Evaluator()
    row, = evaluator.run([task],tmp_path)
    assert row["success"]==row["furnished"]==0 and row["absrel"] is None
    with pytest.raises(ValueError):
        evaluator.run([task,task],tmp_path)


@pytest.mark.skipif(not os.environ.get("METRICS_GPU"),reason="requires evaluation GPU")
def test_api(tmp_path):
    import cv2
    from xl import Evaluator
    x = np.zeros((300,420,3),"u1")
    x[184:] = 190
    y = x.copy()
    mask = np.zeros(x.shape[:2],"u1")
    mask[160:260,125:310]=255
    y[mask>0]=90
    task = dict(id="synthetic",house_id="one",room_type="Bedroom",view=0,repeat=0,seed=17,split="real",status="ok")
    for k,data in dict(x=x,raw=y+1,output=y,mask=mask,protected=mask*0).items():
        task[k]=str(tmp_path/(k+".png"))
        assert cv2.imwrite(task[k],data)
    evaluator = Evaluator()
    rows = evaluator.run([task|dict(mode=m) for m in "ABCD"],tmp_path)
    assert len(rows)==4 and all(r["outside_equal"] and not r["raw_outside_equal"] for r in rows)
    assert all(r["absrel"] is None and r["common_visible"]==r["visible"] for r in rows)
    assert (tmp_path/"rows.csv").exists()


def test_train_categories(tmp_path):
    import json
    from xl_dimensions import ranges
    categories = ["Loveseat Sofa","Foo Sofastool","accessory/bedding","Sideboard / Console Table"]
    boxes = [dict(category=category,size_m=[1.8,.85,.7]) for category in categories]
    (tmp_path/"geometry").write_text(json.dumps(dict(boxes=boxes)))
    path = tmp_path/"pool.jsonl"
    path.write_text(json.dumps(dict(geometry="geometry")))
    sizes = ranges(tmp_path,path)
    assert list(sizes)==["sofa"] and sizes["sofa"]["n"]==1


def test_dim_stats():
    from xl_calibrate import statistics
    objects = [dict(kind="sofa",rel_error=.12,height_error=.18),dict(kind="sofa",rel_error=.20)]
    stats = statistics(objects)
    row = stats[(stats.kind=="sofa")&(stats.dimension=="span")].iloc[0]
    assert row["n"]==2 and row["within15"]==.5 and row["median"]==pytest.approx(.16)


def test_wait_complete_group(tmp_path):
    import json
    from xl import Evaluator
    from xl_watch import Stage
    queue = tmp_path/"_system/queue"
    for name in ("base_compare","compare"):
        (queue/name).mkdir(parents=True)
    job = dict(id="stub",house_id="one",repeat=0,seed=1,status="refusal",split="compare")
    def submit(folder,modes):
        (queue/folder/"01.done").write_text("".join(json.dumps(job|dict(mode=m))+"\n" for m in modes))
    submit("base_compare",["A0","wide"])
    stage = Stage(tmp_path,"compare",1)
    model = Evaluator()
    assert not stage.tick(model) and not (tmp_path/"compare/metrics/rows.csv").exists()
    submit("compare","ABCD")
    assert stage.tick(model)
    path = tmp_path/"compare/metrics/rows.jsonl"
    assert len(path.read_text().splitlines())==6
    mtime = path.stat().st_mtime_ns
    assert Stage(tmp_path,"compare",1).tick(model)
    assert mtime==path.stat().st_mtime_ns


def test_wait_freeze(tmp_path):
    from xl import Evaluator
    from xl_watch import Stage
    queue = tmp_path/"_system/queue/test"
    queue.mkdir(parents=True)
    (queue/"01.done").write_text("malformed")
    assert not Stage(tmp_path,"test",1).tick(Evaluator())
