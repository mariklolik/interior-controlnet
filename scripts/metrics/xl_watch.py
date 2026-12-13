import argparse
import fcntl
import json
import time
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from xl import Evaluator,key,load,save


ROOT = Path("reports/xl01")
COUNTS = dict(compare=120,test=400,real=120)


def atomic(path,data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,allow_nan=False))
    temp.replace(path)


class Stage:
    def __init__(self,root,name,count):
        self.name = name
        self.count = count
        self.system = root/"_system"
        self.cache = self.system/"calibration/watch"/name
        self.cache.mkdir(parents=True,exist_ok=True)
        self.out = root/name/"metrics"
        self.folders = ["base_compare","compare"] if name=="compare" else [name]
        self.modes = ["A0","wide",*"ABCD"] if name=="compare" else ["A0",*"ABCD"]
        self.seen = set()
        self.pending = defaultdict(dict)
        self.done = {}
        self.finished = False

    def collect(self):
        for folder in self.folders:
            queue = self.system/"queue"/folder
            if any(queue.glob("*.failed")):
                raise RuntimeError(f"generation failed in {folder}")
            for path in sorted(set(queue.glob("*.done"))-self.seen):
                for task in load(path):
                    group = key(task)[:3]
                    mode = task["mode"]
                    if task["split"]!=self.name or mode not in self.modes:
                        raise ValueError(f"unexpected split or mode in {folder}")
                    if mode in self.pending[group] or group in self.done:
                        raise ValueError(f"duplicate task in {folder}")
                    self.pending[group][mode] = task
                self.seen.add(path)
        if len(self.pending)+len(self.done)>self.count:
            raise ValueError("unexpected number of groups")

    def complete(self):
        self.out.mkdir(parents=True,exist_ok=True)
        hashes = [self.done[k] for k in sorted(self.done)]
        marker = self.out/"complete.json"
        if not marker.exists() or json.loads(marker.read_text())!=hashes or not all(
                (self.out/f"{name}.{ext}").exists() for name in ("rows","objects") for ext in ("jsonl","csv")):
            rows,objects = [],[]
            for token in hashes:
                result = json.loads((self.cache/(token+".json")).read_text())
                rows.extend(result["rows"])
                objects.extend(result["objects"])
            if len({key(r) for r in rows})!=self.count*len(self.modes):
                raise ValueError("incomplete or duplicate output")
            save(self.out,"objects",objects)
            save(self.out,"rows",rows)
            atomic(marker,hashes)
        self.finished = True
        print("complete",self.name,len(hashes)*len(self.modes),flush=True)

    def tick(self,model):
        if self.finished:
            return True
        if self.name!="compare" and not (self.system/"final_config.yaml").is_file():
            return False
        self.collect()
        ready = [k for k,v in self.pending.items() if len(v)==len(self.modes)]
        for group in ready[:4]:
            if (self.system/"calibration/watch.stop").exists():
                break
            tasks = [self.pending[group][m] for m in self.modes]
            token = sha256(json.dumps(tasks,sort_keys=True).encode()).hexdigest()
            path = self.cache/(token+".json")
            if not path.exists():
                rows,objects = model.evaluate(tasks,verbose=False)
                atomic(path,dict(rows=rows,objects=objects))
            self.done[group]=token
            del self.pending[group]
            if len(self.done)==1 or len(self.done)%10==0:
                print(self.name,len(self.done),self.count,flush=True)
        if len(self.done)==self.count:
            self.complete()
        return self.finished


def watch(parts):
    system = ROOT/"_system/calibration"
    stages = [Stage(ROOT,name,COUNTS[name]) for name in parts]
    locks = [(stage.cache/"lock").open("a") for stage in stages]
    for lock in locks:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    model = Evaluator()
    start = time.monotonic()
    while not (system/"watch.stop").exists():
        before = sum(len(s.done) for s in stages)
        for stage in stages:
            stage.tick(model)
        state = {s.name:dict(groups=len(s.done),pending=len(s.pending),target=s.count,
                             files=len(s.seen),complete=s.finished) for s in stages}
        atomic(system/"watch.progress.json",state | dict(seconds=round(time.monotonic()-start,1)))
        if all(s.finished for s in stages):
            break
        if before==sum(len(s.done) for s in stages):
            time.sleep(3)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("parts",nargs="*",default=list(COUNTS))
    args=parser.parse_args()
    if not set(args.parts)<=set(COUNTS):
        parser.error("expected compare, test or real")
    watch(args.parts)
