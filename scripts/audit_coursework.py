"""Read-only coursework audit: dataset, completed steps, recovered weights and results."""
from pathlib import Path
import collections,csv,gzip,hashlib,json,math,re,struct,statistics
import numpy as np
import torch
from torchvision.datasets import MNIST
from src.common import ROOT,SEEDS,IDS,Data,evaluate,dump
from src.quantization import load_artifact,audit

def digest(p,algorithm='sha256'):
    h=hashlib.new(algorithm)
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()

def equal_state(a,b):
    assert a.keys()==b.keys()
    for k in a:assert torch.equal(a[k].cpu(),b[k].cpu()),k

def effective(state):
    out={k:v for k,v in state.items() if not k.endswith(('weight_orig','weight_mask'))}
    for k,v in state.items():
        if k.endswith('weight_orig'):
            prefix=k[:-11];out[prefix+'weight']=v*state[prefix+'weight_mask']
    return out

def main():
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    result={'review_date':'2026-11-29','root':str(ROOT)}
    manifest=json.loads((ROOT/'results/manifest.json').read_text())
    for rel,meta in manifest['files'].items():assert digest(ROOT/rel)==meta['sha256'],rel
    result['unchanged_manifest_files']=len(manifest['files'])
    dataset=[]
    for name,md5 in MNIST.resources:
        gz=ROOT/'data/MNIST/raw'/name;raw=gz.with_suffix('')
        assert digest(gz,'md5')==md5
        payload=gzip.decompress(gz.read_bytes());assert payload==raw.read_bytes()
        magic,n=struct.unpack('>II',payload[:8])
        if magic==2051:
            h,w=struct.unpack('>II',payload[8:16]);assert (h,w)==(28,28) and len(payload)==16+n*h*w
        else:
            assert magic==2049 and len(payload)==8+n and max(payload[8:])==9
        assert n==(60000 if name.startswith('train') else 10000)
        dataset.append(dict(file=name,samples=n,official_md5_match=True,raw_gzip_agree=True))
    ix=np.load(ROOT/'data/split_indices.npz');tr=set(ix['train'].tolist());va=set(ix['val'].tolist())
    assert len(tr)==50000 and len(va)==10000 and not tr&va and tr|va==set(range(60000))
    for key,n in [('cal',1024),('cal_large',4096),('fit',10000)]:assert len(set(ix[key].tolist()))==n and set(ix[key].tolist())<=tr
    result['dataset']=dict(official_samples=70000,train=50000,validation=10000,test=10000,resources=dataset,splits_disjoint=True,calibration_within_training=True)
    print('DATASET PASS: complete 70000 MNIST samples and official checksums',flush=True)
    checkpoint_runs=[];formal_epochs=0
    for seed in SEEDS:
        base=torch.load(ROOT/f'artifacts/{seed}/B.pt',map_location='cpu',weights_only=False)['state_dict']
        for name in ['B','D','C','U50-FT','U80-FT','U90-FT','S25-FT','S50-FT']:
            rd=ROOT/f'runs/{name}/{seed}';hist=json.loads((rd/'history.json').read_text());budget=8 if name in ['B','D'] else 3
            assert [x['epoch'] for x in hist]==list(range(1 if budget==8 else 0,budget+1))
            ck=torch.load(rd/'checkpoints/last.pt',map_location='cpu',weights_only=False)
            assert ck['epoch']==budget and ck['history']==hist
            chosen=max(hist,key=lambda x:(x['val_accuracy'],-x['val_loss']))
            assert tuple(ck['bestkey'])==(chosen['val_accuracy'],-chosen['val_loss'])
            meta=json.loads((rd/'metrics.json').read_text());assert chosen['epoch']==meta['selected_epoch']
            deploy=torch.load(ROOT/f'artifacts/{seed}/{name}.pt',map_location='cpu',weights_only=False)
            equal_state(effective(ck['best']),deploy['state_dict'])
            final=torch.load(rd/'checkpoints/epoch_final.pt',map_location='cpu',weights_only=False)
            equal_state(ck['model'],final['state_dict'])
            expected_steps=math.ceil(50000/128)*budget
            steps=[int(s['step'].item()) for s in ck['optimizer']['state'].values()]
            assert len(steps)==8 and set(steps)=={expected_steps},(name,seed,steps)
            for k in ['rng_python','rng_numpy','rng_cpu','rng_cuda']:assert k in ck
            checkpoint_runs.append(dict(name=name,seed=seed,epochs=budget,optimizer_steps=expected_steps,selected_epoch=chosen['epoch'],best_weights_equal_deployment=True))
            formal_epochs+=budget
        for ratio in [50,80,90]:
            name=f'U{ratio}-before';m=torch.load(ROOT/f'runs/{name}/{seed}/checkpoints/masked.pt',map_location='cpu',weights_only=False)['state_dict']
            for k,v in base.items():assert torch.equal(v,m[k if not k.endswith('weight') else k+'_orig'])
            deploy=torch.load(ROOT/f'artifacts/{seed}/{name}.pt',map_location='cpu',weights_only=False)['state_dict']
            equal_state(effective(m),deploy)
            ft=torch.load(ROOT/f'runs/U{ratio}-FT/{seed}/checkpoints/last.pt',map_location='cpu',weights_only=False)['best']
            total=removed=0;removed_abs=[];kept_abs=[]
            for key,mask in m.items():
                if not key.endswith('weight_mask'):continue
                assert torch.equal(mask,ft[key]);w=m[key[:-4]+'orig'].abs()
                total+=mask.numel();removed+=int((mask==0).sum())
                removed_abs.append(float(w[mask==0].max()));kept_abs.append(float(w[mask!=0].min()))
            assert removed==round(total*ratio/100) and max(removed_abs)<=min(kept_abs)+1e-12
        for ratio in [25,50]:
            name=f'S{ratio}-before';meta=json.loads((ROOT/f'runs/{name}/{seed}/metrics.json').read_text());deleted=meta['pruned_indices']
            keep=[]
            for layer,deleted_ids in zip(['conv1','conv2','fc1'],deleted):
                w=base[layer+'.weight'];score=w.abs().flatten(1).sum(1).numpy();order=np.lexsort((np.arange(len(score)),score))
                assert sorted(order[:round(len(score)*ratio/100)].tolist())==deleted_ids
                keep.append([i for i in range(len(score)) if i not in deleted_ids])
            i1,i2,ih=keep;cols=[49*i+j for i in i2 for j in range(49)]
            expected={'conv1.weight':base['conv1.weight'][i1],'conv1.bias':base['conv1.bias'][i1],'conv2.weight':base['conv2.weight'][i2][:,i1],'conv2.bias':base['conv2.bias'][i2],'fc1.weight':base['fc1.weight'][ih][:,cols],'fc1.bias':base['fc1.bias'][ih],'fc2.weight':base['fc2.weight'][:,ih],'fc2.bias':base['fc2.bias']}
            deploy=torch.load(ROOT/f'artifacts/{seed}/{name}.pt',map_location='cpu',weights_only=False)['state_dict'];equal_state(expected,deploy)
    log=(ROOT/'logs/run.log').read_text();epoch_lines=re.findall(r'^(\S+) seed=(\d+) epoch=(\d+)/(\d+) val=',log,re.M)
    assert len(epoch_lines)==102 and len(set(epoch_lines))==102 and formal_epochs==102
    result['recovery']=dict(checkpoint_runs=checkpoint_runs,formal_epochs=102,unique_logged_epochs=102,duplicate_logged_epochs=0,masked_before_and_finetune_masks_agree=True,structured_deletions_match_baseline=True,optimizer_and_rng_states_present=True,historical_stops=['environment installation TLS','quantization import and smoke compatibility','nonstructured deployment export filenames','chat/session pauses'],finding='Complete data, complete epoch sequences, correct update counts and deployed best weights; no result loss or change found after recovery.')
    print('RECOVERY PASS: 24 training runs, 102 epochs, exact best-weight and optimizer-step checks',flush=True)
    data=Data();rechecks=[];quant=[]
    for seed in SEEDS:
        for name in IDS:
            m=load_artifact(name,seed);p=ROOT/f'runs/{name}/{seed}/metrics.json';meta=json.loads(p.read_text())
            assert digest(ROOT/f'artifacts/{seed}/{name}.pt')==meta['checkpoint_hash']
            fresh=evaluate(m,data.loader('test'))
            assert fresh['accuracy']==meta['test_accuracy_cpu'] and abs(fresh['loss']-meta['test_loss'])<1e-6 and abs(fresh['macro_f1']-meta['macro_f1'])<1e-12,(name,seed,fresh,meta)
            with (p.parent/'predictions.csv').open() as f:pred=list(csv.DictReader(f))
            assert len(pred)==10000 and 100*sum(x['target']==x['prediction'] for x in pred)/10000==fresh['accuracy']
            if name.startswith('Q'):
                layers=audit(m);assert len(layers)==4 and all(x['dtype']=='torch.qint8' for x in layers)
                quant.append(dict(name=name,seed=seed,quantized_core_layers=4))
            rechecks.append(dict(name=name,seed=seed,accuracy=fresh['accuracy'],loss=fresh['loss'],macro_f1=fresh['macro_f1'],matches_original=True))
            print('FORWARD MATCH',name,seed,flush=True)
    raw=[json.loads(s) for s in (ROOT/'results/benchmark_raw.jsonl').read_text().splitlines()]
    groups=collections.Counter((x['name'],x['seed'],x['batch'],bool(x.get('retry'))) for x in raw)
    assert sum(not x.get('retry',False) for x in raw)==480 and set(groups.values())=={5}
    records=json.loads((ROOT/'results/benchmark.json').read_text())
    for item in records:
        group=[x for x in raw if x['name']==item['experiment_id'] and x['seed']==item['seed'] and x['batch']==item['batch']]
        if any(x.get('retry') for x in group):group=[x for x in group if x.get('retry')]
        assert len(group)==5
        latency=statistics.median(x['median'] for x in group)*1000
        assert abs(latency-item['latency_ms'])<1e-12 and all(x['cpu_affinity']==[2] and x['threads']==1 for x in group)
    result['evaluation']=dict(rechecked_models=rechecks,quantized_models=quant,primary_timing_measurements=480,retry_timing_measurements=50,all_96_model_batch_conditions_have_five_selected_rounds=True,original_timing_summaries_reproduced=True)
    main_source=(ROOT/'report/main.tex').read_text()
    sections_complete=all('\\input{sections/'+x+'}' in main_source for x in ['task','theory','implementation','results','views'])
    assert sections_complete
    result['requirements']={'MNIST_and_simple_CNN':True,'network_training':True,'dropout_and_pruning':True,'INT8_PTQ':True,'five_report_sections':sections_complete,'PPT_tool_reference':{'Torch-Pruning':'actually used for structural pruning','PyTorch':'training, masking and CPU PTQ','Brevitas':'PTQ/QAT reference; PTQ implemented using PyTorch','Keras_Colab':'reference alternatives; remote PyTorch workflow chosen'}}
    result['passed']=True;dump(ROOT/'results/review_20261129.json',result)
    print('ALL COURSEWORK AUDIT CHECKS PASSED',flush=True)
if __name__=='__main__':main()
