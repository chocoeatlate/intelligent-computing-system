import json,time,random
import numpy as np
import torch
from torch.utils.benchmark import Timer
from .common import ROOT,SEEDS,IDS,Data,dump
from .quantization import load_artifact

def run():
    data=Data();loader=data.loader('test',128);x=next(iter(loader))[0].contiguous()
    models={(seed,name):load_artifact(name,seed) for seed in SEEDS for name in IDS}
    path=ROOT/'results/benchmark_raw.jsonl';existing=[]
    if path.exists():existing=[json.loads(l) for l in path.read_text().splitlines()]
    done={(r['seed'],r['name'],r['batch'],r['round']) for r in existing}
    with torch.inference_mode(),open(path,'a',buffering=1) as f:
        for repeat in range(5):
            order=list(models);random.Random(20261127+repeat).shuffle(order)
            for seed,name in order:
                m=models[seed,name]
                for batch in [1,128]:
                    if (seed,name,batch,repeat) in done:continue
                    z=x[:batch].contiguous()
                    for _ in range(50):m(z)
                    t=Timer('m(z)',globals=dict(m=m,z=z),num_threads=1).blocked_autorange(min_run_time=1.)
                    r=dict(seed=seed,name=name,batch=batch,round=repeat,median=t.median,iqr=t.iqr,number_per_run=t.number_per_run,raw_times=t.raw_times,threads=1,cpu_affinity=sorted(__import__('os').sched_getaffinity(0)))
                    f.write(json.dumps(r)+'\n');existing.append(r)
            print('BENCH ROUND',repeat+1,flush=True)
    # One predetermined extra measurement set if the within-measurement IQR exceeds 10%.
    for seed,name in models:
        for batch in [1,128]:
            primary=[r for r in existing if r['seed']==seed and r['name']==name and r['batch']==batch and not r.get('retry',False)]
            if max(r['iqr']/r['median'] for r in primary)<=.1:continue
            m=models[seed,name];z=x[:batch].contiguous()
            for repeat in range(5):
                if any(r.get('retry') and r['seed']==seed and r['name']==name and r['batch']==batch and r['round']==repeat for r in existing):continue
                with torch.inference_mode():
                    for _ in range(50):m(z)
                    t=Timer('m(z)',globals=dict(m=m,z=z),num_threads=1).blocked_autorange(min_run_time=1.)
                r=dict(seed=seed,name=name,batch=batch,round=repeat,retry=True,median=t.median,iqr=t.iqr,number_per_run=t.number_per_run,raw_times=t.raw_times,threads=1,cpu_affinity=sorted(__import__('os').sched_getaffinity(0)))
                with open(path,'a') as f:f.write(json.dumps(r)+'\n')
                existing.append(r)
            print('BENCH RETRY',name,seed,batch,flush=True)
    rows=[]
    for (seed,name),m in models.items():
        for batch in [1,128]:
            r=[a for a in existing if a['seed']==seed and a['name']==name and a['batch']==batch]
            if any(a.get('retry') for a in r):r=[a for a in r if a.get('retry')]
            med=float(np.median([a['median'] for a in r]));iqr=float(np.percentile([a['median'] for a in r],75)-np.percentile([a['median'] for a in r],25))
            rows.append(dict(seed=seed,experiment_id=name,batch=batch,latency_ms=med*1000,round_iqr_ms=iqr*1000,throughput=batch/med,measurement_iqr_ratio_max=max(a['iqr']/a['median'] for a in r)))
    dump(ROOT/'results/benchmark.json',rows)
