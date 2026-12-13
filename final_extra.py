import json,math,time,statistics,torch,numpy as np
from pathlib import Path
from training_lab_code.checkpoint import read_checkpoint
from training_lab_code.student import forward_loss
from transformer_lab_code.model import TransformerLM
from tokenizer_lab_code.storage import file_sha256,load_model,write_json
from generation_lab_code.sampling import generate
from lab_tools.train import run
from lab_tools.plot import plot

root=Path('var/final_extra')
base=Path('var/final_lab')
data=base/'data'
long=base/'long'
ck=long/'step5000.pt'
def read(p):return json.loads(p.read_text())
@torch.no_grad()
def main():
    payload=read_checkpoint(ck)
    assert payload['iteration']==5000 and payload['extra']['data_identity']==file_sha256(data/'manifest.json')
    manifest=read(data/'manifest.json')
    assert file_sha256(data/'valid.npy')==manifest['valid']['sha256']
    assert file_sha256(data/'tokenizer.json')==manifest['tokenizer_sha256']
    m=TransformerLM(**payload['extra']['config']['model'],device='cuda')
    m.load_state_dict(payload['model'])
    m.eval()
    a=np.load(data/'valid.npy',mmap_mode='r')
    sums=0.
    rows=[]
    for start in range(0,len(a)-1,2048):
        count=min(2048,len(a)-1-start)
        for off,n in [(0,count//256*256),(count//256*256,count%256)]:
            if not n:continue
            z=torch.tensor(a[start+off:start+off+n+1].astype('int64'),device='cuda')
            loss=forward_loss(m,z[:-1].view(-1,min(n,256)),z[1:].view(-1,min(n,256)),'bf16').item()
            assert math.isfinite(loss)
            sums+=n*loss
            rows.append([start+off,n,loss])
        if start+count==131072:short=sums/131072
    assert sum(row[1] for row in rows)==len(a)-1
    assert abs(short-read(long/'summary.json')['val_loss'])<.001
    avg=sums/(len(a)-1)
    report=dict(positions=len(a)-1,loss=avg,ppl=math.exp(avg),short=short,checkpoint=file_sha256(ck),data=payload['extra']['data_identity'])
    print(report,flush=True)
    write_json(root/'validation.json',report)
    write_json(root/'windows.json',rows)
    tok=load_model(data/'tokenizer.json')
    eos=manifest['eos_id']
    results=[]
    for temp,p in [(1.,.9),(.6,.9),(1.3,.9),(1.,.7),(1.,1.)]:
        group=[]
        for j in range(3):
            old=read(long/f'sample_5000_{j}.json')
            prompt=old['prompt']
            ids=tok.encode(prompt)
            for seed in [42,123,456]:
                x=torch.tensor([ids],device='cuda')
                y=generate(m,x,256,temp,p,eos,seed)[0,len(ids):].tolist()
                if (temp,p,seed)==(1.,.9,42):assert y==old['continuation_ids']
                stop=y[-1]==eos
                tokens=y[:-1] if stop else y
                pairs=list(zip(tokens,tokens[1:]))
                group.append(dict(prompt=prompt,seed=seed,temp=temp,p=p,ids=y,text=tok.decode(tokens),length=len(tokens),eos=stop,d2=len(set(pairs))/len(pairs) if pairs else None))
        write_json(root/f'samples_{temp}_{p}.json',group)
        rec=dict(temp=temp,p=p,eos=sum(r['eos'] for r in group),length=statistics.mean(r['length'] for r in group),d2=statistics.mean(r['d2'] for r in group if r['d2'] is not None))
        print(rec,flush=True)
        results.append(rec)
    write_json(root/'sampling.json',results)
if __name__=='__main__':
    root.mkdir(exist_ok=True)
    if not (root/'lr10'/'summary.json').exists() and not (root/'lr10').exists():
        cfg=read(Path('var/finish_lab/base/config.json'))
        cfg['training'].update(max_lr=10.,min_lr=1.,save_every=50)
        write_json(root/'lr10.json',cfg)
        run(root/'lr10.json','var/tinystories_m4_data',root/'lr10','cuda')
    main()
    if (root/'lr10/metrics.jsonl').exists():
        plot([Path('var/finish_lab/base_high'),base/'lr_1',root/'lr10'],root/'extreme.svg')
