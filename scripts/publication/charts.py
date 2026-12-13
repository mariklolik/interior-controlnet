from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scripts.publication.stats import paper

navy='#14344b'
teal='#007b75'
rust='#b84b22'
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#ccd7dd','text.color':navy,'xtick.color':navy,'ytick.color':navy})


def deltas(df,key):
    subset=df[df.metric==key].set_index('contrast').loc[['D-A','B-A','C-A','A-A0'],['delta','low','high']]
    return subset*(100 if key in ['success','furnished'] else 1)


def save(fig,path):
    fig.savefig(path,dpi=185,bbox_inches='tight',pad_inches=.1)
    plt.close(fig)


def differences(path):
    frame=pd.read_csv(path/'test_contrasts.csv')
    fig,axes=plt.subplots(1,4,figsize=(11,3.1),constrained_layout=True)
    for i,(key,title) in enumerate([('bf1','Boundary F1'),('absrel','AbsRel'),('furnished','Мебель, п.п.'),('success','Успех, п.п.')]):
        data=deltas(frame,key)
        ax=axes[i]
        ax.axvline(0,color='#87929e',lw=1,ls='--')
        for j,r in enumerate(data.itertuples()):
            c=rust if j==0 else teal
            ax.plot([r.low,r.high],[j,j],lw=2.5,color=c)
            ax.scatter(r.delta,j,s=52,color=c,zorder=3)
        ax.set_yticks(range(4),['D − A','B − A','C − A','A − A₀'] if not i else ['']*4)
        ax.set_ylim(3.55,-.55)
        ax.tick_params(length=0,pad=6)
        ax.locator_params(axis='x',nbins=3)
        ax.grid(axis='y',color='#e4eaee')
        ax.set_axisbelow(True)
        ax.set_title(title,fontsize=12,weight='bold')
    save(fig,path/'effects.png')


def training(path):
    history=pd.read_json(path/'history.jsonl',lines=True)
    tune=pd.read_csv(path/'tuning.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,3.1),constrained_layout=True)
    ax=axes[0]
    ax.plot(history.step,history.weighted,color='#acc4d2',lw=.8)
    ax.plot(history.step,history.weighted.rolling(16).mean(),color=teal,lw=2,label='Среднее за 16 шагов')
    ax.set_title('Взвешенная ошибка шума')
    ax.legend(frameon=False,fontsize=9)
    ax=axes[1]
    for s,c in [(.5,rust),(1.,teal)]:
        keys=['baseline']+[f'check{k}_{s}' for k in range(1,5)]
        scores=tune.groupby('tag').success.mean().reindex(keys)
        ax.plot(np.arange(5)*56,scores*100,'o-',color=c,label=f'LoRA × {s:.1f}')
    ax.set_title('Успех на 12 комнатах, %')
    ax.set_ylim(76,99)
    ax.legend(frameon=False,fontsize=9,ncol=2)
    for ax in axes:
        ax.set_xticks(np.arange(5)*56)
        ax.set_xlabel('Шаг оптимизатора')
        ax.axvline(112,color=navy,ls=':',lw=1)
    save(fig,path/'training.png')


def draw(path=paper):
    training(path)
    differences(path)


if __name__=='__main__':
    draw()
