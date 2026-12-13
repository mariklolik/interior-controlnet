from selection import freeze, sha
from design import run,system,read


assert len(read(system/'train.jsonl'))==3180
assert len(read(system/'calibration.jsonl'))==120
freeze('protocol',dict(
    version=1,calibration_sha256=sha(run/'calibration.csv'),calibration_objects_sha256=sha(run/'calibration_objects.csv'),
    data='independent01, seed 20261213, ordered acceptance, one room per house',
    calibration='40 smallest SHA256(house_id) from train, 120 views, never optimize',
    train='3180 views, 1060 homes, all remaining, 3 epochs, random seed 17, batch 8, AdamW 1e-4, rank 16',
    validation='16 views, one per house, rotating across room types in stable hash order, seed 17',
    tests='all 200 test + 200 test_openings, separate estimates and focus subgroups',
    locked={s:sha(system/f'{s}.jsonl') for s in ('train','validation','calibration','test','test_openings','test_blind','test_openings_blind')},
    budget_hours=12,seeds=[17,42,123],steps=25,guidance=1.0,baseline_strength=.75,baseline_control=.7,
    comparison='primary D minus A on test mean semantic boundary F1, other comparisons and interactions descriptive',
    improvement='95% paired lower bound on D-A BF1 >0, report depth independently (upper bound <0 for improvement), verify common support',
    inference='same noise per seed across all four modes, DPT minmax nearest bright, canny 30/85 sigma 1.1, oracle validation only',
    furniture='ADE20K relevant area >=2.5% and normalized mean change >=1%. Bed for bedrooms, table or chair for dining, sofa or armchair for living, either set for mixed',
    success=.9,furniture_note='Diagnostic only. Reference Y detection 104/120 and X 0/120. Keep threshold even if no model passes.',
    selection='A on validation. Among epochs passing 90% maximize BF1 then minimize AbsRel, else maximize furnished first. Same rule for B and C scales independently. First in search order on ties.',
    grid=[.4,.7,1.],boundary=dict(target=.85,tolerance_px=5,mask_dilation_px=6,
        aggregation='mean over nonempty classes including extras as zero, missing zero, hidden excluded, repeat on common visible support',
        caveat='Diagnostic. X F1 0.659 and Y F1 0.575. Window and door reliability limited. No threshold relaxation.'),
    depth=dict(target=.10,estimator='Depth Anything V2 Small',alignment='8 robust iterations on alternating 16px tiles in inverse depth. Evaluate complement, ignore invalid and report coverage. X error .0274 Y .0379.'),
    physical=dict(target=.15,eligible='all calibrated cameras, floor/wall recalls >=.4 and >=96 visible boundary pixels each',
        measurement='floor span, point sensitivity 3px <=20%, angle downward ray y<-0.1. Category reference P5 short side to P95 diagonal on calibration. Door distance <0.4m flag, floor tolerance 5cm.',
        caveat='Diagnostic. 50 matched spans of 333 detections. Class medians for tables and sofas exceed tolerance. No physical fit claim.'),
    realism='Blind 12 houses per test, seed 17, shuffled, separate instruction and realism 1-5. Lower 95% bound vs A > -0.2. DDPO aesthetic proxy cannot confirm realism.',
    uncertainty='5000 percentile bootstrap replicates, seed 20261213, complete quartets per metric, average views and seeds by house then resample houses, disclose missingness and failures',
    contrasts=['B-A','C-A','D-A','D-B','D-C','D-B-C+A'],
    conclusion='Only claim combined success if geometry improves, furnished >=90%, realism noninferior and instruments reliable. No real-photo inference without clearance.'
))
