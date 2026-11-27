import argparse,copy,json,os,subprocess,time
import torch
from .common import ROOT,SEEDS,IDS,Data,dump,seed_all,evaluate,env,source_hash,sha
from .model import SmallCNN
from .training import train_all,prune_all,unstructured,structured
from .quantization import quantize_all,convert,audit,load_artifact

def smoke(data):
    seed_all(42);m=SmallCNN();assert sum(p.numel() for p in m.parameters())==206922
    m.cuda();o=torch.optim.Adam(m.parameters(),lr=.003)
    x,y=next(iter(data.loader('train',128)));x=x.cuda();y=y.cuda()
    for i in range(200):
        o.zero_grad();z=m(x);l=torch.nn.functional.cross_entropy(z,y);l.backward();o.step()
    acc=100*(m(x).argmax(1)==y).float().mean().item();assert acc>=95,acc
    u=unstructured(m.cpu(),.8);o=torch.optim.Adam(u.parameters(),lr=.001)
    o.zero_grad();u(x.cpu()).sum().backward();o.step()
    assert all(torch.all(l.weight[l.weight_mask==0]==0) for l in u.modules() if hasattr(l,'weight_mask'))
    for ratio,shape in [(.25,(12,24,96)),(.5,(8,16,64))]:
        s,ix=structured(m,ratio);assert (s.conv1.out_channels,s.conv2.out_channels,s.fc1.out_features)==shape
    q=convert(m,data);a=audit(q)
    assert q(torch.zeros(128,1,28,28)).shape==(128,10)
    z=torch.linspace(-1,1,784).reshape(1,1,28,28)
    with torch.inference_mode():
        reference=q(z)
        for _ in range(5):assert torch.equal(reference,q(z))
    dump(ROOT/'results/smoke.json',dict(overfit_accuracy=acc,quantized_layers=a,passed=True))
    print('SMOKE PASS',acc,flush=True)

def freeze(data):
    rows=[]
    for seed in SEEDS:
        for name in IDS:
            m=load_artifact(name,seed);v=evaluate(m,data.loader('val'))
            p=ROOT/f'runs/{name}/{seed}/metrics.json';r=json.loads(p.read_text());r.update(val_accuracy_cpu=v['accuracy'],val_loss_cpu=v['loss'],config_hash=sha(ROOT/'configs/experiment.json'))
            dump(p,r);rows.append(r)
    valid=[]
    for name in [x for x in IDS if not x.endswith('before')]:
        diffs=[next(r['val_accuracy_cpu'] for r in rows if r['seed']==s and r['experiment_id']=='B')-next(r['val_accuracy_cpu'] for r in rows if r['seed']==s and r['experiment_id']==name) for s in SEEDS]
        if sum(diffs)/3<=.5:valid.append(name)
    dump(ROOT/'results/selection.json',dict(eligible=valid,threshold_pp=.5,source_hash=source_hash(),config_hash=sha(ROOT/'configs/experiment.json'),test_used=False))
    print('FROZEN',valid,flush=True)

def test(data):
    import pandas as pd
    for seed in SEEDS:
        for name in IDS:
            m=load_artifact(name,seed);metric,pred=evaluate(m,data.loader('test'),predictions=True)
            p=ROOT/f'runs/{name}/{seed}/metrics.json';r=json.loads(p.read_text());r.update(test_accuracy_cpu=metric['accuracy'],test_loss=metric['loss'],macro_f1=metric['macro_f1'])
            dump(p,r);pd.DataFrame(pred).rename_axis('sample_id').to_csv(p.parent/'predictions.csv')
            print('TEST',name,seed,metric['accuracy'],flush=True)

def fixed_budget(data):
    from .training import load_float,unstructured
    rows=[]
    for seed in SEEDS:
        for name in ['C','U50-FT','U80-FT','U90-FT','S25-FT','S50-FT']:
            s=torch.load(ROOT/f'runs/{name}/{seed}/checkpoints/epoch_final.pt',map_location='cpu',weights_only=False)
            m=SmallCNN(**s['config'])
            if name.startswith('U'):
                m=unstructured(m,int(name[1:3])/100)
            m.load_state_dict(s['state_dict'])
            v=evaluate(m,data.loader('val'));t=evaluate(m,data.loader('test'))
            rows.append(dict(experiment_id=name,seed=seed,epoch=3,val_accuracy=v['accuracy'],test_accuracy=t['accuracy']))
    dump(ROOT/'results/fixed_budget.json',rows)

def verify():
    for seed in SEEDS:
        for name in IDS:
            # A separate fresh Python process loads every artifact, then compares fixed-input output.
            m=load_artifact(name,seed);x=torch.linspace(-1,1,784).view(1,1,28,28)
            with torch.inference_mode():expected=m(x)
            import tempfile
            p=ROOT/'results/reload_output.pt'
            code="import torch; from src.quantization import load_artifact; m=load_artifact(%r,%r); x=torch.linspace(-1,1,784).view(1,1,28,28); torch.save(m(x),%r)"%(name,seed,str(p))
            subprocess.run([os.sys.executable,'-c',code],cwd=ROOT,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            actual=torch.load(p,weights_only=True);torch.testing.assert_close(expected,actual,atol=1e-6,rtol=1e-5)
    p.unlink(missing_ok=True);dump(ROOT/'results/verification.json',dict(independent_process_reloads=48,passed=True))
    print('RELOAD VERIFY PASS',flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',required=True);ap.add_argument('--config',default='configs/experiment.json');ap.add_argument('--resume',action='store_true');a=ap.parse_args()
    if a.stage=='all':
        subprocess.run(['bash',str(ROOT/'scripts/run_all.sh'),'--gpu',os.environ.get('CUDA_VISIBLE_DEVICES') or '1','--resume'],cwd=ROOT,check=True)
        return
    torch.set_num_threads(1 if a.stage in ['benchmark','verify'] else 4);torch.set_num_interop_threads(1)
    config=json.loads((ROOT/a.config).read_text())
    assert config['seeds']==SEEDS and config['batch_size']==128 and config['epochs']==8 and config['finetune_epochs']==3, 'Unsupported config: update implementation before running changed settings'
    if a.stage=='environment':env();return
    if a.stage=='verify':verify();return
    if a.stage=='benchmark':
        from .benchmark import run
        run();return
    if a.stage=='summarize':
        from .summarize import run
        run();return
    data=Data()
    if a.stage=='test':
        test(data);fixed_budget(data);return
    {'data':lambda:print('DATA READY',data.mean,data.std,flush=True),'smoke':lambda:smoke(data),'train':lambda:train_all(data),'prune':lambda:prune_all(data),'quantize':lambda:quantize_all(data),'freeze':lambda:freeze(data),'test':lambda:test(data)}[a.stage]()
if __name__=='__main__':main()
