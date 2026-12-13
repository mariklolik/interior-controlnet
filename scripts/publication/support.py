import ast
import json
import sys
from hashlib import sha256
from pathlib import Path

import matplotlib as mpl
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.metrics.supports import project


RUN = Path("reports/xl01")
CAL = RUN/"_system/calibration"
OUT = RUN/"figures"
HOUSE = "7e07a2a4-fead-40b8-8172-a430c150b733"
INK = "#162d42"
SUB = "#405973"
TEAL = "#006c73"
RUST = "#b34013"
RULE = "#c8d6dd"


def probe(points,camera,floor):
    offsets = np.array([[0,0],[3,0],[-3,0],[0,3],[0,-3]])
    probes = (np.array(points)[:,None,:]+offsets).reshape(-1,2)
    a,b = project(probes,camera,floor).reshape(2,5,2)
    lengths = np.linalg.norm(a[:,None,:]-b,axis=2)
    span = float(lengths[0,0])
    delta = float(abs(lengths-span).max())
    return dict(contact_px=points,support_xz_m=[a[0].tolist(),b[0].tolist()],span_m=span,span_lo=span-delta,
                span_hi=span+delta,sensitivity_m=delta,slope_px=float(np.diff(np.array(points),axis=0)[0,1]/
                np.diff(np.array(points),axis=0)[0,0]))


def collect():
    root = Path("data/front_v2/independent01/validation")/HOUSE
    record = json.loads((root/"record.json").read_text())
    source = CAL/"validation_objects.csv"
    ref = pd.read_csv(source)
    entry, = ref[(ref.id==HOUSE+"_0")&(ref.gt_instance==4)].to_dict("records")
    path = RUN/"compare/metrics/objects.csv"
    if not path.exists():
        path = CAL/"illustration/objects.csv"
    obs = pd.read_csv(path)
    selection = obs[(obs.id==HOUSE+"_1")&(obs["mode"]=="A0")&(obs.repeat==0)&(obs.kind=="sofa")&(obs.status=="ok")]
    result, = selection.to_dict("records")
    floor = record["floor_y_m"]
    cameras = [f["camera"] for f in record["frames"]]
    report = dict(house_id=HOUSE,floor_xz_m=record["floor_xz_m"],floor_y_m=floor,
                  floor_area_m2=record["floor_area_m2"],cameras=cameras,
                  train=json.loads((CAL/"ranges.json").read_text())["sofa"],
                  selection="Illustrative validation case, sofa support in two views of one room, first A0 repeat",
                  perturbation="Maximum absolute span change for independent axial shifts of either endpoint by 3 px",
                  review_method="Leg endpoints chosen visually by the assistant for the sensitivity illustration only",
                  review=probe([[122,390],[390,376]],cameras[1],floor))
    for label,idx,row,rgb in (("reference",0,entry,root/"0_y.png"),
                              ("generation",1,result,RUN/"compare"/(HOUSE+"_1")/"0/A0/out.png")):
        values = probe(ast.literal_eval(row["contact_px"]),cameras[idx],floor)
        assert abs(values["span_m"]-row["span_m"])<1e-5
        values.update(view=idx,image=str(rgb),sha256=sha256(rgb.read_bytes()).hexdigest(),
                      inside_conservative=bool(row["inside_conservative"]))
        report[label] = values
    box = next(b for b in record["boxes"] if b["instance"]==4)
    rotation = np.array(box["local_to_world"])[:3,:3]
    rotation /= np.linalg.norm(rotation,axis=0)
    half = np.array(box["size_m"])[::2]/2
    footprint = (np.array([[-1,-1],[-1,1],[1,1],[1,-1]])*half) @ rotation[::2,::2].T
    ref = report["reference"]
    ref["footprint"] = (footprint+np.array(box["center_m"])[::2]).tolist()
    ref.update({k:entry[k] for k in ("rel_error","height_error","gt_span_m","gt_height_m",
                                    "height_m","height_lo","height_hi")})
    ref.update({k:ast.literal_eval(entry[k]) for k in ("top_px","base_px")})
    report["generation"].update(seed=int(result["seed"]),mode="A0",repeat=0)
    return report


def fmt(value,n=2):
    return f"{value:.{n}f}".replace(".",",")


def stroke(ax,points,color,manual=False):
    x,y = np.array(points).T
    line, = ax.plot(x,y,color=color,lw=2.8,ls="--" if manual else "-",marker="D" if manual else "o",
                    ms=6,mec="white",mew=1,zorder=5)
    line.set_path_effects([effects.Stroke(linewidth=5,foreground="white"),effects.Normal()])


def panel(ax,report,ref):
    row = report["reference" if ref else "generation"]
    with Image.open(row["image"]) as image:
        ax.imshow(image)
    stroke(ax,row["contact_px"],TEAL)
    if ref:
        stroke(ax,[row["base_px"],row["top_px"]],RUST,True)
    else:
        stroke(ax,report["review"]["contact_px"],RUST,True)
    ax.set_axis_off()
    ax.set_title("Эталон Y   ·   вид 0" if ref else "Генерация A₀   ·   вид 1",loc="left",pad=9)


def plan(ax,report,ref):
    row = report["reference" if ref else "generation"]
    floor = np.array(report["floor_xz_m"])
    ax.fill(*floor.T,color="#ecf1f3",ec=INK,lw=1.6)
    if ref:
        polygon = np.array(row["footprint"])
        ax.fill(*polygon.T,color="#c7d4dd",ec=SUB,lw=1.25,ls="--")
    else:
        stroke(ax,report["review"]["support_xz_m"],RUST,True)
    eye = np.array(report["cameras"][row["view"]]["eye"])[::2]
    segment = np.array(row["support_xz_m"])
    for p in segment:
        ax.plot(*np.stack([eye,p]).T,ls=":",color=SUB,lw=1.2)
    stroke(ax,segment,TEAL)
    ax.scatter(*eye,s=90,marker="^",color=INK,zorder=4)
    ax.text(*eye,"  Камера",fontsize=11,va="center",color=INK)
    x,z = floor.min(0)
    ax.plot([x,x+1],[z-.40,z-.40],lw=2,color=INK,marker="|",ms=9)
    ax.text(x+1.12,z-.40,"1 м",va="center",fontsize=11,color=INK)
    ax.set_aspect("equal")
    ax.margins(.065)
    ax.set_axis_off()
    ax.set_title("План пола   ·   "+fmt(report["floor_area_m2"],1)+" м²",loc="left",pad=9)


def description(ax,report,ref):
    ax.set_axis_off()
    row = report["reference" if ref else "generation"]
    def text(y,label,color=INK,size=12,bold=False):
        ax.text(0,y,label,color=color,fontsize=size,transform=ax.transAxes,va="top",
                fontweight="bold" if bold else "normal")
    def span(y,entry,color,title):
        text(y,title,color,13,True)
        text(y-.105,f'{fmt(entry["span_m"])} м   [{fmt(entry["span_lo"])}–{fmt(entry["span_hi"])}]',INK,16,True)
    span(.99,row,TEAL,"По нижней границе маски")
    if ref:
        text(.74,f'Эталон вдоль отрезка {fmt(row["gt_span_m"])} м',SUB)
        text(.64,f'Ошибка пролёта {fmt(100*row["rel_error"],1)}%',SUB)
        text(.48,"Вертикаль над опорой",RUST,13,True)
        text(.37,f'{fmt(row["height_m"])} м   [{fmt(row["height_lo"])}–{fmt(row["height_hi"])}]',INK,16,True)
        text(.22,f'Высота в сцене {fmt(row["gt_height_m"])} м',SUB)
        text(.12,f'Ошибка высоты {fmt(100*row["height_error"],1)}%',SUB)
    else:
        span(.68,report["review"],RUST,"По видимым концам ножек")
        delta = abs(row["span_m"]-report["review"]["span_m"])
        text(.39,f'Разница {fmt(delta)} м',INK,13,True)
        text(.26,"Маска заканчивается у сиденья",SUB)
        text(.16,"и пропускает тонкие ножки.",SUB)
        text(.06,"Истинный размер неизвестен.",SUB)


def draw(report):
    mpl.rcParams.update({"font.family":"DejaVu Sans","axes.titleweight":"bold","axes.titlecolor":INK,
                         "axes.titlesize":13,"figure.facecolor":"white"})
    fig,axes = plt.subplots(2,3,figsize=(12.7,8.4),gridspec_kw={"width_ratios":[1,1,1.22]})
    fig.subplots_adjust(left=.025,right=.985,top=.93,bottom=.10,hspace=.28,wspace=.16)
    for (a,b,c),ref in zip(axes,(True,False)):
        panel(a,report,ref)
        plan(b,report,ref)
        description(c,report,ref)
    for y in (.525,.083):
        fig.add_artist(plt.Line2D([.028,.96],[y,y],transform=fig.transFigure,lw=1,color=RULE))
    fig.text(.028,.046,"В скобках приведён диапазон при сдвиге точек на ±3 пикселя. Серый прямоугольник на плане показывает",fontsize=11,color=SUB)
    fig.text(.028,.020,"границы эталонного дивана. По одному отрезку нельзя проверить глубину дивана и ширину прохода.",fontsize=11,color=SUB)
    fig.savefig(OUT/"support.png",dpi=220,bbox_inches="tight",pad_inches=.12)
    plt.close(fig)


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    values = collect()
    draw(values)
    (OUT/"support.json").write_text(json.dumps(values,indent=2,allow_nan=False))
