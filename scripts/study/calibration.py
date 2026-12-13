import pandas as pd
from design import run,system,read
from selection import metrics


def summarize_calibration():
    rows=metrics('calibration')
    df=pd.DataFrame(read(system/'metrics/calibration/objects.jsonl'))
    assert len(rows)==960 and rows.id.nunique()==120
    cols=['bf1','bf1_present','absrel','visible','depth_coverage','furnished','mask_iou_y',
          'floor_f1','wall_f1','door_f1','window_f1']
    scores=rows.groupby('mode')[cols].mean(numeric_only=False)
    assert not rows[rows['mode']=='X'].furnished.any()
    assert scores.loc['depth_exact','absrel']<1e-5
    objects=df.loc[(df['mode']=='Y')&df.kind.notna()]
    spans=objects.groupby('kind').agg(candidates=('id','size'),estimated=('span_m','count'),
                 matched=('rel_error','count'),median_error=('rel_error','median'),mean_error=('rel_error','mean'))
    print(scores.round(4).to_string())
    print(spans.to_string())
    print('median relative error',objects.rel_error.median())
    scores.to_csv(run/'calibration.csv')
    spans.to_csv(run/'calibration_objects.csv')
    return scores,spans


if __name__=='__main__':
    summarize_calibration()
