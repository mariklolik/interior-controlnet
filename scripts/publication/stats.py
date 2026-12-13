import hashlib
from pathlib import Path
import sys
import numpy as np
import pandas as pd

root=Path('reports/xl01')
paper=root/'paper'
metrics=['success','furnished','bf1','absrel','visible','common_bf1','common_absrel','common_visible',
         'depth_coverage','quality','lpips','inside_lpips','common_lpips','inside_absrel','inside_visible',
         'seam','wall_f1','window_f1','door_f1','floor_f1','gt_bf1','raw_bf1','raw_absrel','raw_lpips',
         'raw_outside_changed_px','protected_overlap','empty','block','fusion','cropped','contact','object_fraction',
         'window_occlusion','door_occlusion','seconds','peak_mib','mask_area']
pairs=[('D','A'),('B','A'),('C','A'),('A','A0'),('A0','wide'),('D','B'),('D','C')]


def check(frame,n,name):
    modes={'A0','A','B','C','D'}
    if name=='compare':
        modes.add('wide')
    if len(frame)!=n*len(modes)*4 or frame.house_id.nunique()!=n or frame.duplicated(['house_id','repeat','mode']).any():
        raise ValueError('incomplete or duplicated rows')
    assert set(frame['mode'])==modes and set(frame.repeat)=={0,1,2,3}
    assert set(frame.status)<={'ok','refusal','error'}
    assert frame.groupby(['house_id','repeat']).seed.nunique().max()==1
    assert frame.query("mode!='wide'").groupby('house_id').mask_sha256.nunique().max()==1
    assert frame.query("status=='ok'").outside_equal.eq(1).all()
    assert frame.query("status!='ok'").success.eq(0).all()
    for r in frame.itertuples():
        s=hashlib.sha256(f'interior-v1|{r.house_id}|{r.view}|{r.repeat}'.encode()).hexdigest()[:8]
        assert int(s,16)==r.seed


def interval(values,rng):
    a=values.to_numpy(dtype=float)
    if len(a)==0:
        return np.nan,np.nan
    bootstrap=rng.integers(len(a),size=(5000,len(a)))
    return np.quantile(a[bootstrap].mean(1),[.025,.975])


def estimates(df,keys=metrics):
    rng=np.random.default_rng(20261214)
    out=[]
    for key in keys:
        if key not in df:
            continue
        table=df.pivot(index=['house_id','repeat'],columns='mode',values=key).astype(float)
        for a,b in pairs:
            if a not in table or b not in table:
                continue
            valid=table[[a,b]].dropna()
            avg=valid.groupby(level=0).mean()
            d=avg[a]-avg[b]
            lo,hi=interval(d,rng)
            out.append(dict(contrast=a+'-'+b,metric=key,a=avg[a].mean(),b=avg[b].mean(),delta=d.mean(),
                            low=lo,high=hi,groups=len(avg),pairs=len(valid)))
    return pd.DataFrame(out)


def summary(df):
    rng=np.random.default_rng(20261214)
    result=[]
    for mode,s in df.groupby('mode'):
        keys=[k for k in metrics if k in s]
        s=s.copy()
        s.loc[s.status!='ok','seconds']=np.nan
        agg=s.groupby('house_id')[keys].mean()
        r=dict(mode=mode,attempts=len(s),generated=int((s.status=='ok').sum()),
               refusals=int((s.status=='refusal').sum()),errors=int((s.status=='error').sum()),
               homes=len(agg),hits=int(s.furnished.sum()),passes=int(s.success.sum()))
        for k in keys:
            v=agg[k].dropna()
            r[k]=v.mean()
            r[k+'_n']=len(v)
            if k in ['success','furnished','bf1','absrel']:
                r[k+'_low'],r[k+'_high']=interval(v,rng)
        result.append(r)
    return pd.DataFrame(result)


def slices(df):
    df=df.copy()
    for key in ['floor_area_m2','has_window','has_door']:
        df[key]=df.groupby('house_id')[key].transform('max')
    df['size']=pd.cut(df.floor_area_m2,[0,15,30,100],labels=['small','medium','large'])
    for k in ['room_type','has_window','has_door','size']:
        for v,d in df.groupby(k,observed=True):
            for m,sub in d.groupby('mode'):
                values=sub.groupby('house_id')[['success','furnished','bf1','absrel']].mean()
                yield dict(attribute=k,stratum=v,mode=m,groups=len(values),**values.mean().to_dict())


def calculate(path,part):
    df=pd.read_csv(path/f'{part}.csv',dtype={'id':str,'house_id':str})
    check(df,100 if part=='test' else 30,part)
    table=summary(df)
    table.to_csv(path/(part+'_summary.csv'),index=False)
    estimates(df).to_csv(path/(part+'_contrasts.csv'),index=False)
    if part=='test':
        pd.DataFrame(slices(df)).to_csv(path/'subgroups.csv',index=False)
    print(table[['mode','attempts','generated','passes','hits','success','furnished','bf1','absrel']].round(4).to_string(index=False))
    return table


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else paper
    for part in ('test','compare'):
        calculate(folder,part)
