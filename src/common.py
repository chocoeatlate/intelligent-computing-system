from pathlib import Path
import os,json,hashlib,random,subprocess,time
import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import f1_score
from torchvision.datasets import MNIST

ROOT=Path(__file__).resolve().parents[1]
SEEDS=[42,2026,3407]
IDS=['B','D','C','U50-before','U50-FT','U80-before','U80-FT','U90-before','U90-FT','S25-before','S25-FT','S50-before','S50-FT','Q-B','Q-S25','Q-S50']

def dump(p,x):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix(p.suffix+'.tmp'); q.write_text(json.dumps(x,indent=2,ensure_ascii=False,default=str)); q.replace(p)

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def seed_all(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)

def strat(y,n,s):
    return next(StratifiedShuffleSplit(n_splits=1,test_size=n,random_state=s).split(np.zeros(len(y)),y))[1]

class Data:
    def __init__(self):
        a=MNIST(ROOT/'data',train=True,download=True); b=MNIST(ROOT/'data',train=False,download=True)
        y=a.targets.numpy(); p=ROOT/'data/split_indices.npz'
        if not p.exists():
            val=strat(y,10000,20261127);train=np.setdiff1d(np.arange(60000),val)
            cal=train[strat(y[train],4096,20261128)]
            cal_small=cal[strat(y[cal],1024,20261128)]
            fit=train[strat(y[train],10000,20261129)]
            np.savez(p,train=train,val=val,cal=cal_small,cal_large=cal,fit=fit)
        ix=np.load(p)
        assert len(set(ix['train'])&set(ix['val']))==0
        assert len(np.union1d(ix['train'],ix['val']))==60000
        x=a.data.float().unsqueeze(1)/255
        stats=ROOT/'data/splits.json'
        if stats.exists():cfg=json.loads(stats.read_text());mean,std=cfg['mean'],cfg['std']
        else:
            mean=x[ix['train']].mean().item();std=x[ix['train']].std(unbiased=False).item()
            dump(stats,dict(mean=mean,std=std,indices_sha256=sha(p),class_counts={k:np.bincount(y[ix[k]],minlength=10).tolist() for k in ix.files}))
        x=(x-mean)/std;xt=(b.data.float().unsqueeze(1)/255-mean)/std
        self.parts={k:TensorDataset(x[ix[k]],a.targets[ix[k]]) for k in ix.files}
        self.parts['test']=TensorDataset(xt,b.targets)
        self.mean,self.std=mean,std
    def loader(self,k,batch=256,seed=None,gpu=False):
        return DataLoader(self.parts[k],batch_size=batch,shuffle=seed is not None,generator=torch.Generator().manual_seed(seed or 0),num_workers=2 if gpu else 0,pin_memory=gpu,persistent_workers=gpu)

@torch.inference_mode()
def evaluate(m,loader,device='cpu',predictions=False):
    m.eval();loss=0.;correct=0;n=0;ys=[];ps=[];cs=[]
    for x,y in loader:
        z=m(x.to(device));y=y.to(device)
        loss+=torch.nn.functional.cross_entropy(z,y,reduction='sum').item()
        p=z.argmax(1);correct+=(p==y).sum().item();n+=len(y)
        ys.extend(y.cpu().tolist());ps.extend(p.cpu().tolist())
        if predictions:cs.extend(z.softmax(1).max(1).values.cpu().tolist())
    r=dict(accuracy=100*correct/n,loss=loss/n,macro_f1=f1_score(ys,ps,average='macro'),samples=n)
    if predictions:return r,dict(target=ys,prediction=ps,confidence=cs)
    return r

def source_hash():
    h=hashlib.sha256()
    for p in sorted((ROOT/'src').glob('*.py')):h.update(p.name.encode());h.update(p.read_bytes())
    return h.hexdigest()

def env():
    import torchvision,platform
    from importlib.metadata import version
    dump(ROOT/'results/environment.json',dict(host=platform.node(),platform=platform.platform(),python=platform.python_version(),executable=os.sys.executable,torch=torch.__version__,torchvision=torchvision.__version__,cuda_runtime=torch.version.cuda,engines=torch.backends.quantized.supported_engines,selected_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),torch_threads=torch.get_num_threads(),gpu=subprocess.getoutput('nvidia-smi --query-gpu=index,uuid,name,driver_version --format=csv,noheader'),cpu=subprocess.getoutput('lscpu'),packages={p:version(p) for p in ['numpy','pandas','matplotlib','scikit-learn','torch-pruning']},source_hash=source_hash()))
