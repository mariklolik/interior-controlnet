from scripts.xl.inputs import home,run,system,data,kind,instruction,negative,read
from scripts.editor.data import sha
import yaml


def protocol():
    inputs=[home/(k+'.jsonl') for k in ('pool','train','calibration','validation','preview','tune','compare','test')]
    inputs.extend([system/'training/hash.sha256',data/'_system/manifest.json',home/'_system/holdout_manifest.json'])
    return dict(study='xl01',source='independent01, new holdout 100 new apartments by type, seed 20261214',
                frozen={str(p):sha(p) for p in inputs},train=dict(n=890,homes=518,rank=16,alpha=16,dropout=.05,
                epochs=3,checks=6,batch=8,lr=.00005,weight_decay=.01,warmup=.05,text_dropout=.10,
                optimizer='AdamW cosine',fp='bf16, fp32 vae loss and trainables',loss='region + 0.1 exterior',
                pilot='100 steps on 16, fixed-noise, compare MSE; clean initialization after pilot'),
                commands='scripts.xl',architecture='9-channel SDXL Inpainting, attention LoRA',
                settings=dict(steps=25,cfg=6.,strength=.95,scheduler='EulerDiscrete',resolution=1024,feather=7,
                    prompts=[instruction(r) for r in ['Bedroom','LivingRoom','DiningRoom']],negative=negative,
                    seed='sha256(interior-v1|house_id|view|repeat)[:8] base16',repeat=[0,1,2,3]),
                thresholds=dict(furniture_area=.02,change=12,visible_furniture=.9,boundary=.85,pixels=5,
                    absrel=.10,dimension_median=.15,object_guard=6,passage_m=.8,realism=-.2,furnishing_margin=-.05),
                metrics='OneFormer X and output, ZoeDepth independent scale disjoint tiles, spatial LPIPS, SigLIP proxy. Geometry reliable only if X/Y pass thresholds at 90% coverage.',
                analysis='D-A primary, B-A and C-A exploratory, A-A0 training. Equal means per home, paired 5000 bootstrap percentile, nulls excluded per metric. Refusal and errors fail furnishing.',
                accept='D-A lower BF1>0, upper AbsRel<0, pass reliable absolute targets, furnishing lower >= -0.05, human realism lower > -0.2. Missing evidence open. LoRA also needs lower furnishing gain >0.',
                choices='12 ordered tune houses, repeat 0. Compare 0.5/1 each check, rank reliable geometry then success, furnishing, lower AbsRel, earlier. Stop on two checks below best. Keep diagnostic if none pass.',
                grid='20 tune houses 12:32, 5 folds by index mod 5, one repeat. Shared scales .2/.4 x starts 0/.6 for B/C/D. Maximize minimum furnished, mean BF1, lower AbsRel. Additional raw vs edited maps on 4 tune.',
                comparison='30 validation houses, 4 repeats A0, wide, A-D. E0 historical masks unavailable, omit historical reconstruction. Test 100 and private transfer 30 x4x5, repeat means. Blind first 12 by hash repeat 0.',
                limits='up to 12 h, 6 H100 if available, 1.52-2.44 s per synthetic image batch4, peak 36530 MiB, allow 12 GPU-hours and 150 GB, no human responses assumed')


if __name__=='__main__':
    dst=system/'protocol.yaml'
    content=yaml.safe_dump(protocol(),sort_keys=False,allow_unicode=True)
    if dst.exists():
        assert dst.read_text()==content
    dst.write_text(content)
    dst.with_suffix('.sha256').write_text(sha(dst)+'  '+str(dst)+'\n')
    print(sha(dst))
