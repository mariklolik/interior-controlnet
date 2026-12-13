import json
import time
from pathlib import Path

import cv2
import pandas as pd

from evaluate import read
from scores import STRUCTURE,boundaries,visible
from xl_cache import DATA,CAL,calibration
from xl_calibrate import statistics
from xl_dimensions import dimensions,ranges
from xl_models import Predict


def main():
    cv2.setNumThreads(1)
    pool = Path("data/xl01/pool.jsonl")
    train = ranges(DATA,pool)
    path = CAL/"ranges.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(train,indent=2))
    tmp.replace(path)
    rows = [json.loads(s) for s in (DATA/"validation.jsonl").read_text().splitlines()]
    assert len(rows)==200 and not {r["house_id"] for r in rows}&{r["house_id"] for r in calibration()}
    model = Predict()
    objects = []
    start = time.monotonic()
    for i in range(0,len(rows),4):
        batch = rows[i:i+4]
        images = [read(DATA/r[k],True) for r in batch for k in ("x","y")]
        predictions = model(images[0],images)
        for row,x,y in zip(batch,predictions[::2],predictions[1::2],strict=True):
            metrics = boundaries(STRUCTURE[x.seg],STRUCTURE[y.seg],visible(y.seg))
            record = json.loads((DATA/row["geometry"]).read_text())
            instances = read(DATA/row["instances_y"])
            measured = dimensions(y.seg,record,row["view"],metrics,train,instances)
            keys = {k:row[k] for k in ("id","house_id","room_type","view")}
            objects.extend(keys | obj for obj in measured)
        if i%20==0 or i+4==len(rows):
            print(i+len(batch),round(time.monotonic()-start,1),flush=True)
    pd.DataFrame(objects).to_csv(CAL/"validation_objects.csv",index=False)
    stats = statistics(objects)
    stats.to_csv(CAL/"validation_dimensions.csv",index=False)
    print(stats.to_string())


if __name__=="__main__":
    main()
