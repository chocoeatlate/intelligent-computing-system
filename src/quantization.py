import copy,json
import torch
import torch.ao.quantization.backend_config.utils
from torch.ao.quantization import get_default_qconfig_mapping
from torch.ao.quantization.backend_config.x86 import get_x86_backend_config
from torch.ao.quantization.backend_config import get_fbgemm_backend_config
from torch.ao.quantization.quantize_fx import prepare_fx,convert_fx
from .common import ROOT,dump,sha,evaluate
from .model import SmallCNN
from .training import load_float,atomic_save

BACKEND='x86' if 'x86' in torch.backends.quantized.supported_engines else 'fbgemm'
def prepare(m):
    # PyTorch 2.5.1 quantized_resize_cpu_ rejects the strict determinism guard.
    # This applies to CPU deployment only; GPU training stays strictly deterministic.
    torch.use_deterministic_algorithms(False)
    torch.backends.quantized.engine=BACKEND
    cfg=get_x86_backend_config() if BACKEND=='x86' else get_fbgemm_backend_config()
    return prepare_fx(m.cpu().eval(),get_default_qconfig_mapping(BACKEND),(torch.zeros(1,1,28,28),),backend_config=cfg),cfg

def convert(m,data,key='cal'):
    obs,cfg=prepare(copy.deepcopy(m))
    with torch.inference_mode():
        for x,y in data.loader(key,128):obs(x)
    q=convert_fx(obs,backend_config=cfg)
    return q

def audit(q):
    layers=[]
    for n,m in q.named_modules():
        if callable(getattr(m,'weight',None)):
            w=m.weight()
            if isinstance(w,torch.Tensor) and w.is_quantized:
                a=dict(layer=n,type=str(type(m)),dtype=str(w.dtype),shape=list(w.shape),qscheme=str(w.qscheme()))
                if w.qscheme() in [torch.per_channel_affine,torch.per_channel_symmetric]:a.update(scales=w.q_per_channel_scales().tolist(),zero_points=w.q_per_channel_zero_points().tolist(),axis=w.q_per_channel_axis())
                else:a.update(scale=w.q_scale(),zero_point=w.q_zero_point())
                layers.append(a)
    assert len(layers)==4, layers
    return layers

def load_artifact(name,seed):
    s=torch.load(ROOT/f'artifacts/{seed}/{name}.pt',map_location='cpu',weights_only=False)
    m=SmallCNN(**s['config']);m.dropout=torch.nn.Identity()
    if not s['quantized']:m.load_state_dict(s['state_dict']);return m.eval()
    torch.backends.quantized.engine=s['backend'];obs,cfg=prepare(m)
    with torch.inference_mode():obs(torch.zeros(1,1,28,28))
    q=convert_fx(obs,backend_config=cfg);q.load_state_dict(s['state_dict']);return q.eval()

def quantize_all(data):
    candidates=[]
    for seed in [42,2026,3407]:
        for parent,name in [('B','Q-B'),('S25-FT','Q-S25'),('S50-FT','Q-S50')]:
            m=load_float(parent,seed);m.dropout=torch.nn.Identity()
            q=convert(m,data);a=audit(q)
            pv=evaluate(m,data.loader('val'));qv=evaluate(q,data.loader('val'))
            candidates.append(dict(seed=seed,parent=parent,name=name,model=q,audit=a,parent_val=pv,val=qv))
    defaults=[{k:v for k,v in c.items() if k not in ['model','audit']} for c in candidates]
    alternative_results=[]
    use_large=any(c['parent_val']['accuracy']-c['val']['accuracy']>.5 for c in candidates)
    if use_large:
        alt=[]
        for c in candidates:
            q=convert(load_float(c['parent'],c['seed']),data,'cal_large')
            alt.append((q,evaluate(q,data.loader('val'))))
        alternative_results=[dict(seed=c['seed'],name=c['name'],val=v) for c,(q,v) in zip(candidates,alt)]
        use_large=sum(v['accuracy'] for q,v in alt)>sum(c['val']['accuracy'] for c in candidates)
        if use_large:
            for c,(q,v) in zip(candidates,alt):c.update(model=q,val=v,audit=audit(q))
    dump(ROOT/'results/calibration_selection.json',dict(samples=4096 if use_large else 1024,backend=BACKEND,default_results=defaults,alternative_results=alternative_results))
    for c in candidates:
        seed,name,parent=c['seed'],c['name'],c['parent'];q=c['model']
        p=ROOT/f'artifacts/{seed}/{name}.pt'
        s=torch.load(ROOT/f'artifacts/{seed}/{parent}.pt',weights_only=False)
        atomic_save(p,dict(config=s['config'],state_dict=q.state_dict(),quantized=True,backend=BACKEND))
        fixed=torch.linspace(-1,1,784).reshape(1,1,28,28)
        with torch.inference_mode():
            torch.testing.assert_close(q(fixed),load_artifact(name,seed)(fixed),atol=0,rtol=0)
        r=json.loads((ROOT/f'runs/{parent}/{seed}/metrics.json').read_text())
        count=nnz=0
        for layer in q.modules():
            if callable(getattr(layer,'weight',None)):
                w=layer.weight()
                if isinstance(w,torch.Tensor) and w.is_quantized:
                    count+=w.numel()
                    if w.qscheme() in [torch.per_channel_affine,torch.per_channel_symmetric]:
                        dims=[1]*w.ndim;dims[w.q_per_channel_axis()]=-1
                        zero=w.q_per_channel_zero_points().reshape(dims)
                    else:zero=w.q_zero_point()
                    nnz+=(w.int_repr()!=zero).sum().item()
        r.update(weight_count=count,weight_nnz=nnz,weight_sparsity=1-nnz/count)
        r.update(experiment_id=name,parent_id=parent,deploy_bytes=p.stat().st_size,checkpoint_hash=sha(p),quant_backend=BACKEND,quant_coverage=c['audit'],val_accuracy_cpu=c['val']['accuracy'])
        dump(ROOT/f'runs/{name}/{seed}/metrics.json',r)
        dump(ROOT/f'runs/{name}/{seed}/quantization.json',dict(graph=str(q.graph),layers=c['audit'],qconfig=str(get_default_qconfig_mapping(BACKEND))))
        print(name,seed,c['val'],flush=True)
