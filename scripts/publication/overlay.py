import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scripts.publication.stats import paper


def relative(z,d,s,visible):
    ok=visible&(z>0)&(d>0)
    error=np.full(z.shape,np.nan)
    error[ok]=np.abs(d[ok]*s/z[ok]-1)
    return error


def render():
    from scripts.metrics.xl import Evaluator,context,read,visible,STRUCTURE
    from scores import edge,CLASSES,ITEM
    samples=json.loads((paper/'examples.json').read_text())
    df=pd.read_csv(paper/'test.csv')
    model=Evaluator()
    fig,axes=plt.subplots(2,5,figsize=(12,5.3),layout='constrained')
    for ax,title in zip(axes[0],['X','Сырой выход','Режим A','Границы и мебель','Ошибка глубины']):
        ax.set_title(title,fontsize=12)
    for row,name in zip(axes,['strong','failure']):
        r=df[(df.house_id==samples[name])&(df['mode']=='A')&(df.repeat==0)].iloc[0].to_dict()
        z,_,_=context(r)
        x,raw,out=[read(r[k]) for k in ('x','raw','output')]
        mask=read(r['mask'],False)
        src,(pred,)=model.predict(x,[out])
        keep=visible(pred.seg)
        edge_im=(out*.6).astype('u1')
        edge_im[ITEM[pred.seg]]=[22,147,123]
        for seg,col in [(src,[255,224,45]),(pred.seg,[244,74,148])]:
            for key in CLASSES:
                edge_im[edge(STRUCTURE[seg]==key)&keep]=col
        for ax,im in zip(row,[x,raw,out,edge_im]):
            ax.imshow(im)
        row[0].contour(mask,[.5],colors='#14b7a3')
        row[4].set_facecolor('#ccd7dd')
        cm=plt.get_cmap('magma').with_extremes(bad='#ccd7dd')
        heat=row[4].imshow(relative(z,pred.z,r['depth_scale'],keep),cmap=cm,vmin=0,vmax=.25)
        for ax in row:
            ax.axis('off')
    fig.colorbar(heat,ax=axes[:,-1],shrink=.8)
    fig.savefig(paper/'overlay.jpg',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    render()
