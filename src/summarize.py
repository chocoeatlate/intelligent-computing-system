import json,shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from .common import ROOT,SEEDS,IDS,Data,dump,sha

COLORS=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9']
def run():
    rows=[json.loads((ROOT/f'runs/{n}/{s}/metrics.json').read_text()) for s in SEEDS for n in IDS]
    df=pd.DataFrame(rows);bench=pd.DataFrame(json.loads((ROOT/'results/benchmark.json').read_text()))
    assert len(df)==48 and not df[['test_accuracy_cpu','test_loss','macro_f1']].isna().any().any()
    df.to_csv(ROOT/'results/model_metrics.csv',index=False)
    for b in [1,128]:
        tmp=bench[bench.batch==b].rename(columns={'latency_ms':f'latency_b{b}_ms','throughput':f'throughput_b{b}'})
        df=df.merge(tmp[['seed','experiment_id',f'latency_b{b}_ms',f'throughput_b{b}']],on=['seed','experiment_id'])
    numeric=['val_accuracy_cpu','test_accuracy_cpu','test_loss','macro_f1','parameter_slots','weight_sparsity','dense_macs','deploy_bytes','latency_b1_ms','latency_b128_ms','throughput_b128']
    sm=df.groupby('experiment_id')[numeric].agg(['mean','std']).reindex(IDS)
    sm.to_csv(ROOT/'results/summary.csv')
    selection=json.loads((ROOT/'results/selection.json').read_text());ok=sm.loc[selection['eligible']]
    selection.update(smallest=ok[('deploy_bytes','mean')].idxmin(),fastest=ok[('latency_b1_ms','mean')].idxmin())
    dump(ROOT/'results/selection.json',selection)
    base=sm.loc['B'];records=[]
    for n in IDS:
        r={'id':n}
        for c in numeric:r[c]=dict(mean=float(sm.loc[n,(c,'mean')]),std=float(sm.loc[n,(c,'std')]))
        differences=[df[(df.seed==s)&(df.experiment_id==n)].test_accuracy_cpu.iloc[0]-df[(df.seed==s)&(df.experiment_id=='B')].test_accuracy_cpu.iloc[0] for s in SEEDS]
        r['paired_test_delta_pp_std']=float(np.std(differences,ddof=1))
        r['compression_ratio']=base[('deploy_bytes','mean')]/r['deploy_bytes']['mean']
        r['speedup_b1']=base[('latency_b1_ms','mean')]/r['latency_b1_ms']['mean']
        r['delta_test_pp']=r['test_accuracy_cpu']['mean']-base[('test_accuracy_cpu','mean')]
        records.append(r)
    dump(ROOT/'results/report_summary.json',records)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    figs=ROOT/'results/figures';figs.mkdir(exist_ok=True)
    def save(fig,n):
        fig.savefig(figs/(n+'.pdf'),bbox_inches='tight');fig.savefig(figs/(n+'.svg'),bbox_inches='tight');fig.savefig(figs/(n+'.png'),dpi=300,bbox_inches='tight');plt.close(fig)
    data=Data();images,targets=data.parts['train'].tensors
    fig,axes=plt.subplots(2,10,figsize=(7,1.9),layout='constrained')
    for c in range(10):
        ix=(targets==c).nonzero().flatten()[:2]
        for j in range(2):axes[j,c].imshow(images[ix[j]].squeeze(0)*data.std+data.mean,cmap='gray');axes[j,c].axis('off');axes[j,c].set_title(str(c) if j==0 else '')
    save(fig,'mnist_samples')
    fig,ax=plt.subplots(1,2,figsize=(6.8,2.65),layout='constrained')
    for k,n in enumerate(['B','D']):
        hs=[pd.DataFrame(json.loads((ROOT/f'runs/{n}/{s}/history.json').read_text())) for s in SEEDS]
        for field,style,label in [('fit','--','train subset'),('val','-','validation')]:
            for j,metric in enumerate(['loss','accuracy']):
                ar=np.array([h[f'{field}_{metric}'] for h in hs]);x=np.arange(1,ar.shape[1]+1)
                ax[j].plot(x,ar.mean(0),style,color=COLORS[k],label=f'{n}: {label}')
                ax[j].fill_between(x,ar.mean(0)-ar.std(0,ddof=1),ar.mean(0)+ar.std(0,ddof=1),alpha=.12,color=COLORS[k])
    ax[0].set_ylabel('Cross-entropy');ax[1].set_ylabel('Accuracy (%)')
    for a in ax:a.set_xlabel('Epoch');a.grid(alpha=.18)
    ax[0].legend(fontsize=7);save(fig,'learning_curves')
    fig,ax=plt.subplots(1,2,figsize=(6.8,2.7),layout='constrained')
    for j,(prefix,rs) in enumerate([('U',[50,80,90]),('S',[25,50])]):
        for k,stage in enumerate(['before','FT']):
            a=np.array([[df[(df.experiment_id==f'{prefix}{r}-{stage}')&(df.seed==s)].test_accuracy_cpu.iloc[0] for s in SEEDS] for r in rs])
            ax[j].errorbar(rs,a.mean(1),yerr=a.std(1,ddof=1),marker='o',color=COLORS[k],label=stage,capsize=3)
            for i,r in enumerate(rs):ax[j].scatter(np.array([r-.5,r,r+.5]),a[i],s=12,color=COLORS[k],alpha=.6)
        ax[j].axhline(base[('test_accuracy_cpu','mean')],ls=':',color='gray',label='B')
        ax[j].set_xlabel('Pruned weights (%)' if prefix=='U' else 'Removed outputs per layer (%)');ax[j].set_ylabel('Test accuracy (%)');ax[j].set_xticks(rs);ax[j].legend(fontsize=8);ax[j].grid(alpha=.2)
    save(fig,'pruning_accuracy')
    # Per-layer actual nonzero counts, exported as source table.
    from .quantization import load_artifact
    sparse=[]
    for s in SEEDS:
        for n in ['U50-FT','U80-FT','U90-FT']:
            m=load_artifact(n,s)
            for key in ['conv1','conv2','fc1','fc2']:
                w=getattr(m,key).weight;sparse.append(dict(seed=s,name=n,layer=key,sparsity=1-w.count_nonzero().item()/w.numel()))
    pd.DataFrame(sparse).to_csv(ROOT/'results/layer_sparsity.csv',index=False)
    fig,ax=plt.subplots(figsize=(6.3,2.5),layout='constrained')
    for k,n in enumerate(['U50-FT','U80-FT','U90-FT']):
        d=pd.DataFrame(sparse);d=d[d.name==n]
        for j,key in enumerate(['conv1','conv2','fc1','fc2']):
            vals=d[d.layer==key].sparsity*100;ax.scatter(np.full(3,j)+(k-1)*.17,vals,color=COLORS[k],label=n if j==0 else None,s=23)
    ax.set_xticks(range(4),['Conv1','Conv2','FC1','FC2']);ax.set_ylabel('Actual weight sparsity (%)');ax.set_ylim(0,100);ax.legend(fontsize=8,ncol=3);ax.grid(axis='y',alpha=.2);save(fig,'layer_sparsity')
    deploy=[n for n in IDS if not n.endswith('before')]
    fig,ax=plt.subplots(1,3,figsize=(7,3.4),layout='constrained')
    for j,(col,unit) in enumerate([('deploy_bytes','File size (KiB)'),('latency_b1_ms','Batch 1 latency (ms)'),('throughput_b128','Batch 128 images/s')]):
        for i,n in enumerate(deploy):
            v=df[df.experiment_id==n][col].values/(1024 if col=='deploy_bytes' else 1)
            ax[j].scatter(v,np.full(3,i)+np.array([-.12,0,.12]),s=15,color=COLORS[0]);ax[j].scatter(v.mean(),i,marker='|',s=85,color='black')
        ax[j].set_yticks(range(len(deploy)),deploy if j==0 else []);ax[j].invert_yaxis();ax[j].set_xlabel(unit);ax[j].grid(axis='x',alpha=.2)
    save(fig,'deployment_cost')
    fig,ax=plt.subplots(1,2,figsize=(6.8,2.7),layout='constrained')
    for i,n in enumerate(['B','U90-FT','S25-FT','S50-FT','Q-B','Q-S25','Q-S50']):
        r=next(r for r in records if r['id']==n)
        for j,col in enumerate(['deploy_bytes','latency_b1_ms']):
            x=r[col]['mean']/(1024 if j==0 else 1);y=r['test_accuracy_cpu']['mean']
            ax[j].scatter(x,y,marker='s' if n.startswith('Q') else 'o',s=25,color=COLORS[i%6])
            left_offsets={'B':(-6,-12,'right'),'U90-FT':(-6,5,'right'),'S25-FT':(0,8,'center'),'S50-FT':(5,5,'left'),'Q-B':(5,8,'left'),'Q-S25':(5,-13,'left'),'Q-S50':(5,7,'left')}
            right_offsets={'B':(5,5,'left'),'U90-FT':(5,5,'left'),'S25-FT':(4,5,'left'),'S50-FT':(5,6,'left'),'Q-B':(-5,8,'right'),'Q-S25':(-5,-14,'right'),'Q-S50':(5,7,'left')}
            dx,dy,align=(left_offsets if j==0 else right_offsets)[n]
            ax[j].annotate(n,(x,y),xytext=(dx,dy),ha=align,textcoords='offset points',fontsize=7.5)
    ax[0].set_xlabel('File size (KiB)');ax[1].set_xlabel('Batch 1 latency (ms)')
    for a in ax:a.set_ylim(98.68,99.14);a.margins(x=.12)
    for a in ax:a.set_ylabel('Test accuracy (%)');a.grid(alpha=.2)
    save(fig,'accuracy_cost')
    selected=selection['fastest'];selected=selected if selected.startswith('Q-S') else 'Q-S50'
    names=['B','Q-B',selected]
    matrices=[];error_analysis={}
    for n in names:
        d=pd.read_csv(ROOT/f'runs/{n}/42/predictions.csv')
        cm=confusion_matrix(d.target,d.prediction,labels=range(10));off=cm.copy();np.fill_diagonal(off,0);matrices.append(off)
        ranked=np.argsort(-off.ravel(),kind='stable')[:5]
        error_analysis[n]=dict(errors=int(off.sum()),top_confusions=[dict(true=int(i//10),predicted=int(i%10),count=int(off.ravel()[i])) for i in ranked])
    dump(ROOT/'results/error_analysis.json',error_analysis)
    vmax=max(1,max(m.max() for m in matrices))
    fig,ax=plt.subplots(1,3,figsize=(7,2.65),layout='constrained')
    for a,n in zip(ax,names):
        pred=pd.read_csv(ROOT/f'runs/{n}/42/predictions.csv');cm=confusion_matrix(pred.target,pred.prediction,labels=range(10));off=cm.copy();np.fill_diagonal(off,0)
        im=a.imshow(off,cmap='Blues',vmin=0,vmax=vmax);a.set_title(n);a.set_xlabel('Predicted');a.set_ylabel('True');a.set_xticks(range(10));a.set_yticks(range(10));a.tick_params(labelsize=7)
        for i in range(10):
            for j in range(10):
                if off[i,j]:a.text(j,i,str(off[i,j]),ha='center',va='center',fontsize=7.5,color='white' if off[i,j]>vmax/2 else 'black')
    fig.colorbar(im,ax=ax.ravel().tolist(),label='Error count',fraction=.02,pad=.02)
    save(fig,'confusion_errors')
    pred=pd.read_csv(ROOT/f'runs/{selected}/42/predictions.csv');bad=pred.index[pred.target!=pred.prediction][:12]
    fig,ax=plt.subplots(2,6,figsize=(6.8,2.7),layout='constrained')
    xt,yt=data.parts['test'].tensors
    for a,i in zip(ax.flat,bad):a.imshow(xt[i].squeeze(0)*data.std+data.mean,cmap='gray');a.set_title(f'#{i}: {yt[i]} > {pred.prediction[i]}',fontsize=8);a.axis('off')
    save(fig,'error_samples')
    for typ,columns in [('accuracy',['id','test_accuracy_cpu','test_loss','macro_f1']),('efficiency',['id','parameter_slots','dense_macs','deploy_bytes','latency_b1_ms','throughput_b128'])]:
        lines=[]
        for r in records:
            if typ=='efficiency' and r['id'].endswith('before'):continue
            fields=[r['id']]
            for c in columns[1:]:
                mean,std=r[c]['mean'],r[c]['std']
                if c=='deploy_bytes':mean/=1024;std/=1024
                if c in ['parameter_slots','dense_macs']:fields.append(f'{mean:,.0f}')
                elif c=='test_accuracy_cpu':fields.append(f'{mean:.3f} $\\pm$ {std:.3f}')
                elif c in ['macro_f1','test_loss']:fields.append(f'{mean:.4f}')
                elif c=='latency_b1_ms':fields.append(f'{mean:.4f}')
                else:fields.append(f'{mean:.2f}')
            lines.append(' & '.join(fields)+r' \\')
        (ROOT/f'results/tables/{typ}_rows.tex').write_text('\n'.join(lines)+'\n')
    dump(ROOT/'results/data_profile.json',dict(rows=len(df),seeds=SEEDS,groups=len(IDS),missing={c:int(df[c].isna().sum()) for c in numeric},description=df[numeric].describe().to_dict(),figure_contracts={'learning_curves':'FP32 fit and regularization; mean +/- sample SD, n=3','pruning_accuracy':'Ordered ratios versus before/FT accuracy; individual seeds and SD','deployment_cost':'Per-seed dots for n=3, no mean-only bars','accuracy_cost':'Accuracy versus storage/latency tradeoff','confusion_errors':'Off-diagonal error counts for seed 42; true class rows'}))
    print('SUMMARY COMPLETE',selection,flush=True)
