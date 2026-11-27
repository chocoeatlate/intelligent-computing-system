import copy,os,random,time,json
import numpy as np
import torch
from torch import nn
from torch.nn.utils import prune
import torch_pruning as tp
from .common import ROOT,dump,seed_all,evaluate,sha,source_hash
from .model import SmallCNN,structure,macs

def atomic_save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');torch.save(obj,q);q.replace(p)

def save_float(m,name,seed,parent=None,extra=None):
    cfg=structure(m);cfg['dropout_p']=0.0
    clean=SmallCNN(**cfg).eval()
    state=m.state_dict(); effective={}
    for k,v in clean.state_dict().items():
        if k in state:effective[k]=state[k].detach().cpu()
        else:
            prefix=k[:-6]
            effective[k]=(state[prefix+'weight_orig']*state[prefix+'weight_mask']).detach().cpu()
    clean.load_state_dict(effective);m=clean;m.dropout=nn.Identity()
    p=ROOT/f'artifacts/{seed}/{name}.pt'
    atomic_save(p,dict(config=cfg,state_dict=m.state_dict(),quantized=False))
    slots=sum(p.numel() for p in m.parameters()); weights=[l.weight for l in [m.conv1,m.conv2,m.fc1,m.fc2]]
    total=sum(w.numel() for w in weights);nnz=sum(w.count_nonzero().item() for w in weights)
    r=dict(experiment_id=name,seed=seed,parent_id=parent,config_hash=sha(ROOT/'configs/experiment.json'),config=cfg,parameter_slots=slots,weight_count=total,weight_nnz=nnz,weight_sparsity=1-nnz/total,dense_macs=macs(m),deploy_bytes=p.stat().st_size,checkpoint_hash=sha(p))
    if extra:r.update(extra)
    dump(ROOT/f'runs/{name}/{seed}/metrics.json',r)
    return m

def fit(m,data,name,seed,epochs=8,finetune=False,parent=None):
    rd=ROOT/f'runs/{name}/{seed}';rd.mkdir(parents=True,exist_ok=True)
    seed_all(seed);device='cuda:0';m.to(device)
    opt=torch.optim.Adam(m.parameters(),lr=.0001 if finetune else .001,weight_decay=0)
    sched=None if finetune else torch.optim.lr_scheduler.StepLR(opt,5,.5)
    history=[];best=None;bestkey=None;start=0
    ck=rd/'checkpoints/last.pt'
    if ck.exists():
        meta=rd/'config.json'
        if meta.exists() and json.loads(meta.read_text()).get('config_hash')!=sha(ROOT/'configs/experiment.json'):
            raise RuntimeError('Config changed; refusing checkpoint resume')
        s=torch.load(ck,map_location=device,weights_only=False)
        m.load_state_dict(s['model']);opt.load_state_dict(s['optimizer'])
        if sched:sched.load_state_dict(s['scheduler'])
        history=s['history'];best=s['best'];bestkey=s['bestkey'];start=s['epoch']
        random.setstate(s['rng_python']);np.random.set_state(s['rng_numpy']);torch.set_rng_state(s['rng_cpu'].cpu());torch.cuda.set_rng_state_all([r.cpu() for r in s['rng_cuda']])
    elif finetune:
        v=evaluate(m,data.loader('val',gpu=True),device)
        bestkey=(v['accuracy'],-v['loss']);best=copy.deepcopy({k:v.cpu() for k,v in m.state_dict().items()})
        history.append(dict(epoch=0,val_accuracy=v['accuracy'],val_loss=v['loss'],lr=.0001))
    dump(rd/'config.json',dict(config_hash=sha(ROOT/'configs/experiment.json'),epochs=epochs,finetune=finetune,seed=seed,parent=parent))
    for epoch in range(start+1,epochs+1):
        torch.cuda.synchronize();t=time.perf_counter();m.train();ls=0.;n=0
        loader=data.loader('train',128,seed=seed+epoch,gpu=True)
        for x,y in loader:
            x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True)
            opt.zero_grad(set_to_none=True);z=m(x);loss=nn.functional.cross_entropy(z,y)
            assert torch.isfinite(loss);loss.backward();opt.step();ls+=loss.item()*len(y);n+=len(y)
        v=evaluate(m,data.loader('val',gpu=True),device);f=evaluate(m,data.loader('fit',gpu=True),device)
        torch.cuda.synchronize();elapsed=time.perf_counter()-t
        row=dict(epoch=epoch,online_loss=ls/n,fit_accuracy=f['accuracy'],fit_loss=f['loss'],val_accuracy=v['accuracy'],val_loss=v['loss'],lr=opt.param_groups[0]['lr'],seconds=elapsed)
        history.append(row);key=(v['accuracy'],-v['loss'])
        if bestkey is None or key>bestkey:bestkey=key;best=copy.deepcopy({k:v.cpu() for k,v in m.state_dict().items()})
        if sched:sched.step()
        atomic_save(ck,dict(model=m.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict() if sched else None,epoch=epoch,history=history,best=best,bestkey=bestkey,rng_python=random.getstate(),rng_numpy=np.random.get_state(),rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all()))
        dump(rd/'history.json',history)
        print(f'{name} seed={seed} epoch={epoch}/{epochs} val={v["accuracy"]:.2f} loss={v["loss"]:.4f} seconds={elapsed:.1f}',flush=True)
    atomic_save(rd/'checkpoints/epoch_final.pt',dict(config=structure(m),state_dict={k:v.cpu() for k,v in m.state_dict().items()}))
    m.load_state_dict(best);chosen=max(history,key=lambda r:(r['val_accuracy'],-r['val_loss']))
    out=save_float(m,name,seed,parent,dict(selected_epoch=chosen['epoch'],train_selection_val_accuracy_gpu=chosen['val_accuracy']))
    dump(rd/'config.json',dict(config_hash=sha(ROOT/'configs/experiment.json'),epochs=epochs,finetune=finetune,seed=seed,parent=parent,source_hash=source_hash()))
    torch.cuda.empty_cache()
    return out

def load_float(name,seed):
    s=torch.load(ROOT/f'artifacts/{seed}/{name}.pt',map_location='cpu',weights_only=False)
    m=SmallCNN(**s['config']);m.load_state_dict(s['state_dict']);m.eval();return m

def structured(base,ratio):
    m=copy.deepcopy(base).cpu().eval();layers=[m.conv1,m.conv2,m.fc1];inds=[]
    for l in layers:
        score=l.weight.detach().abs().flatten(1).sum(1).numpy()
        ix=np.lexsort((np.arange(len(score)),score))[:round(len(score)*ratio)]
        inds.append(sorted(ix.tolist()))
    for l,ix in zip(layers,inds):
        with torch.enable_grad():
            dg=tp.DependencyGraph().build_dependency(m,example_inputs=torch.randn(1,1,28,28))
            fn=tp.prune_conv_out_channels if isinstance(l,nn.Conv2d) else tp.prune_linear_out_channels
            group=dg.get_pruning_group(l,fn,idxs=ix)
            assert dg.check_pruning_group(group);group.prune()
    assert m(torch.randn(2,1,28,28)).shape==(2,10)
    m.config=structure(m)
    return m,inds

def unstructured(base,ratio):
    m=copy.deepcopy(base)
    prune.global_unstructured([(l,'weight') for l in [m.conv1,m.conv2,m.fc1,m.fc2]],pruning_method=prune.L1Unstructured,amount=ratio)
    return m

def completed(name,seed):
    p=ROOT/f'artifacts/{seed}/{name}.pt';r=ROOT/f'runs/{name}/{seed}/metrics.json'
    if not p.exists():return False
    if not r.exists():raise RuntimeError(f'Incomplete artifact {name}/{seed}')
    meta=json.loads(r.read_text())
    if meta.get('config_hash')!=sha(ROOT/'configs/experiment.json') or meta['checkpoint_hash']!=sha(p):
        raise RuntimeError(f'Changed config or corrupt artifact {name}/{seed}')
    return True

def train_all(data):
    for seed in [42,2026,3407]:
        seed_all(seed);initial=SmallCNN().state_dict()
        epfile=ROOT/'results/training_budget.json'
        epochs=json.loads(epfile.read_text())['epochs'] if epfile.exists() else 8
        for name,p in [('B',0.),('D',.5)]:
            if not completed(name,seed):
                m=SmallCNN(dropout_p=p);m.load_state_dict(initial)
                fit(m,data,name,seed,epochs)
            if seed==42 and name=='B' and not epfile.exists():
                meta=json.loads((ROOT/'runs/B/42/metrics.json').read_text())
                if meta['train_selection_val_accuracy_gpu']<98:
                    epochs=12;m=SmallCNN();m.load_state_dict(initial);fit(m,data,'B',seed,epochs)
                dump(epfile,dict(epochs=epochs,reason='validation-normality check on first baseline'))
        if not completed('C',seed):fit(load_float('B',seed),data,'C',seed,3,True,'B')

def prune_all(data):
    for seed in [42,2026,3407]:
        base=load_float('B',seed)
        for prefix,ratios in [('U',[.5,.8,.9]),('S',[.25,.5])]:
            for ratio in ratios:
                tag=f'{prefix}{round(ratio*100)}';name=tag+'-FT'
                if completed(name,seed):continue
                seed_all(seed)
                if prefix=='U':m=unstructured(base,ratio);inds=None
                else:m,inds=structured(base,ratio)
                save_float(m,tag+'-before',seed,'B',dict(target_ratio=ratio,pruned_indices=inds))
                if prefix=='U':
                    masks={n:l.weight_mask.clone() for n,l in m.named_modules() if hasattr(l,'weight_mask')}
                    atomic_save(ROOT/f'runs/{tag}-before/{seed}/checkpoints/masked.pt',dict(config=structure(m),state_dict=m.state_dict()))
                fit(m,data,name,seed,3,True,tag+'-before')
                if prefix=='U':
                    for n,l in m.named_modules():
                        if n in masks:assert torch.all(l.weight.detach().cpu()[masks[n]==0]==0)
