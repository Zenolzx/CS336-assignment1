"""Final controlled experiments. Run .venv/bin/python -u final_lab.py from repo root."""
import csv, fcntl, gc, json, math, os, shutil, sys, time
from pathlib import Path
import numpy as np
import finish_lab as f
from finish_lab import save,read,file_sha256,TS
SMOKE='--smoke' in sys.argv
R=Path('var/final_smoke' if SMOKE else 'var/final_lab')
OLD=Path('var/finish_lab')
DATA=R/'data'
SOURCE=Path('var/tinystories_raw')/('train-m4-subset.txt' if SMOKE else 'TinyStoriesV2-GPT4-train.txt')
def prepare():
    if (DATA/'manifest.json').exists(): return
    DATA.mkdir(exist_ok=True)
    tasks=[(chunk,[DATA/f'part{i}.bin']) for i,chunk in enumerate(f.chunks(SOURCE))]
    tok=TS/'tokenizer.json'
    with f.mp.get_context('spawn').Pool(5,f.init_encoder,([tok],)) as pool:
        for i,_ in enumerate(pool.imap_unordered(f.encode_task,tasks),1):
            if i%10==0 or i==len(tasks): print('TinyStories encoding',i,len(tasks),flush=True)
    paths=[v[0] for _,v in tasks]
    n=sum(p.stat().st_size for p in paths)//2
    arr=np.lib.format.open_memmap(DATA/'train.npy',mode='w+',dtype=np.uint16,shape=(n,))
    offset=0
    for p in paths:
        a=np.fromfile(p,dtype=np.uint16)
        arr[offset:offset+len(a)]=a
        offset+=len(a)
    assert offset==n
    arr.flush()
    del arr
    for filename in ['valid.npy','tokenizer.json']:
        shutil.copyfile(TS/filename,DATA/filename)
    m=read(TS/'manifest.json')
    m['train']=dict(tokens=n,dtype='uint16',sha256=file_sha256(DATA/'train.npy'),source_sha256=file_sha256(SOURCE))
    save(DATA/'manifest.json',m)
    for p in paths:p.unlink()
    print('Training pool',n,flush=True)

def config(lr,batch=32,micro=8,long=False):
    cfg=read(OLD/'base/config.json')
    steps=5000 if long else 16000//batch
    every=250 if long else max(1,steps//10)
    if SMOKE: steps,every=(4 if long else 2),1
    cfg['training'].update(total_steps=steps,schedule_steps=steps,batch_size=micro,
        gradient_accumulation=batch//micro,max_lr=lr,min_lr=lr/10,
        warmup_steps=max(1,round(steps*.04)),precision='bf16' if long else 'fp32',
        eval_every=every,save_every=every,eval_batches=1 if SMOKE else 64)
    return cfg

def execute(name,cfg,long=False):
    from lab_tools.train import run,source_digest
    from lab_tools.submission import validate_run
    from training_lab_code.checkpoint import read_checkpoint
    d=R/name
    data=DATA if long else TS
    last=d/'last.pt'
    path=R/(name+'.json')
    if path.exists() and read(path)!=cfg:raise ValueError(name+' config changed')
    save(path,cfg)
    print('\nRUN',name,flush=True)
    if (d/'failure.json').exists() and read(d/'failure.json')['status']=='diverged':
        return None
    if d.exists() and not last.exists():
        d.rename(R/(name+'-partial-'+str(time.time_ns())))
    total=cfg['training']['total_steps']
    step=read_checkpoint(last)['iteration'] if last.exists() else 0
    stops=([2,4] if SMOKE else [500,1000,2500,5000]) if long else [total]
    for end in stops:
        snapshot=d/f'step{end}.pt'
        if step<end or (step==total and not (d/'summary.json').exists() and end==total):
            try:
                run(path,data,d,'cuda',resume=last if last.exists() else None,stop_after=end)
            except FloatingPointError as exc:
                if not (d/'failure.json').exists():save(d/'failure.json',dict(status='diverged',reason=str(exc)))
                print('DIVERGED',name,flush=True)
                return None
            step=end
        if long and step==end and not snapshot.exists():
            os.link(last,snapshot)
    s,c,p=validate_run(d)
    assert c==cfg and p['code_sha256']==source_digest() and p['data_identity']==file_sha256(data/'manifest.json')
    return s['val_loss']

def probe(batch):
    import torch
    from transformer_lab_code.model import TransformerLM
    from training_lab_code.optimizer import AdamW
    from training_lab_code.student import train_step
    m=TransformerLM(**config(.001)['model'],device='cuda')
    optimizer=AdamW(m.parameters(),lr=.001)
    x=torch.randint(4096,(batch,257),device='cuda')
    torch.cuda.reset_peak_memory_stats()
    train_step(m,optimizer,[(x[:,:-1],x[:,1:])])
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated()

def main():
    import torch
    from lab_tools.train import source_digest
    from lab_tools.submission import validate_run
    from lab_tools.plot import plot
    from lab_tools.generate import run as generate
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    R.mkdir(exist_ok=True)
    lock=(R/'lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=dict(script=file_sha256(Path(__file__)),helper=file_sha256(Path('finish_lab.py')),
        code=source_digest(),source=file_sha256(SOURCE),data=file_sha256(TS/'manifest.json'),
        rule='Choose lowest final finite validation loss among stable runs. Compare equal tokens at fixed peak LR 0.001. Long run uses selected LR; 5000 updates BF16.')
    if (R/'plan.json').exists() and read(R/'plan.json')!=plan:raise ValueError('Plan changed')
    save(R/'plan.json',plan)
    scores={}
    lrpaths=[]
    if not SMOKE:
        for name in ['base_low','base','base_high']:
            s,c,p=validate_run(OLD/name)
            assert p['code_sha256']==plan['code'] and p['data_identity']==plan['data']
            assert c==config(c['training']['max_lr'])
            scores[c['training']['max_lr']]=s['val_loss']
            lrpaths.append(OLD/name)
    for lr in ([.003] if SMOKE else [.006,.01,.03,.1,.3,1.]):
        name=f'lr_{lr:g}'
        score=execute(name,config(lr))
        scores[lr]=score
        if (R/name/'metrics.jsonl').exists():lrpaths.append(R/name)
        if score is None or score>=10:break
    plot(lrpaths,R/'lr.svg')
    best=min((k for k,v in scores.items() if v is not None and v<10),key=scores.get)
    save(R/'lr_results.json',dict(loss=scores,selected=best))
    print('Selected LR',best,flush=True)
    capfile=R/'micro.json'
    if not capfile.exists():
        peaks={}
        for b in ([8] if SMOKE else [8,16,32,64,128]):
            gc.collect()
            torch.cuda.empty_cache()
            try:peaks[b]=probe(b)
            except torch.cuda.OutOfMemoryError:
                print('Microbatch OOM',b,flush=True)
                break
            print('Microbatch',b,'peak MiB',round(peaks[b]/2**20),flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        cap=max(b for b,v in peaks.items() if v<=torch.cuda.mem_get_info()[0]*.85 or b==8)
        save(capfile,dict(cap=cap,peaks=peaks))
    cap=read(capfile)['cap']
    batches={}
    paths=[]
    for b in ([1,128] if SMOKE else [1,8,16,32,64,128]):
        name=f'batch_{b}'
        batches[b]=execute(name,config(.001,b,min(b,cap)))
        if (R/name/'metrics.jsonl').exists():paths.append(R/name)
    plot(paths,R/'batch_tokens.svg')
    plot(paths,R/'batch_time.svg','wall_seconds')
    save(R/'batch_results.json',batches)
    prepare()
    loss=execute('long',config(best,long=True),True)
    if loss is None:raise RuntimeError('Long training diverged; inspect logs')
    d=R/'long'
    plot([d],R/'long.svg')
    for step in ([2,4] if SMOKE else [500,1000,2500,5000]):
        for j,prompt in enumerate(['Once upon a time','One day, a little girl','The dog was afraid because']):
            path=d/f'sample_{step}_{j}.json'
            if not path.exists():
                generate(d/f'step{step}.pt',DATA,prompt,path,'cuda',8 if SMOKE else 256,1.,.9,42)
    with (R/'curves.csv').open('w') as stream:
        w=csv.writer(stream)
        w.writerow(['run','step','tokens','seconds','validation_loss'])
        for folder in lrpaths+paths+[d]:
            for line in (folder/'metrics.jsonl').read_text().splitlines():
                row=json.loads(line)
                if 'val_loss' in row:w.writerow([folder.name,row['step'],row['tokens'],row['wall_seconds'],row['val_loss']])
    result=dict(lr=scores,selected=best,batches=batches,long_loss=loss,smoke=SMOKE)
    save(R/'results.json',result)
    print('SMOKE OK' if SMOKE else 'FINAL LAB FINISHED',result,flush=True)
if __name__=='__main__':
    main()
