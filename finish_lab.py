"""CS336 OWT sample. Run from repository root with .venv/bin/python finish_lab.py."""
import os, sys, time, json, subprocess, gzip, shutil, tempfile, functools, multiprocessing as mp
from pathlib import Path
from collections import Counter
import regex
import numpy as np
from tokenizer_lab_code.api import train_counts
from tokenizer_lab_code.common import TrainingResult
from tokenizer_lab_code.pretokenize import PATTERN, _find_chunk_boundaries
from tokenizer_lab_code.storage import file_sha256, save_model, load_model, write_json

ROOT = Path('var/finish_lab')
RAW = ROOT/'raw'
TS = Path('var/tinystories_m4_data')
EOT = '<|endoftext|>'
URL = 'https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/488afadefc224407de5645a3c8c53b64ed923537/'
FILES = {
    'train': (4591240837,'b19ae88cfbc4016b304c348522455fe38ebac48fffed955adcc7191a89e38ccf'),
    'valid': (111785382,'bc73db5da2f19c360836b9c8a88094e13346ec83798c2f40060be39135768c80'),
}
WORKERS = min(6,os.cpu_count() or 1)
def read(path):
    return json.loads(path.read_text())

def save(path,data):
    tmp=path.with_suffix('.writing')
    write_json(tmp,data)
    tmp.replace(path)

def download(split):
    size,sha=FILES[split]
    RAW.mkdir(parents=True,exist_ok=True)
    dest=RAW/f'owt_{split}.txt.gz'
    part=dest.with_suffix('.part')
    if not dest.exists():
        for attempt in range(8):
            offset=part.stat().st_size if part.exists() else 0
            if offset>=size:
                break
            print('Downloading',split,offset,'/',size,flush=True)
            subprocess.run(['curl','-fL','-C','-','--connect-timeout','25','--speed-limit','1024',
                            '--speed-time','90','--progress-bar','-o',str(part),URL+dest.name+'?download=true'])
            if part.exists() and part.stat().st_size==size:
                break
            time.sleep(3+attempt)
        if not part.exists() or part.stat().st_size!=size:
            raise RuntimeError('Incomplete download. Rerun to resume.')
        if file_sha256(part)!=sha:
            part.rename(RAW/f'bad-{split}-{time.time_ns()}')
            raise ValueError('SHA256 mismatch; bad download isolated.')
        part.replace(dest)
    elif file_sha256(dest)!=sha:
        raise ValueError(f'Invalid SHA256: {dest}')
    txt=dest.with_suffix('')
    if not txt.exists():
        print('Extracting',txt,flush=True)
        tmp=txt.with_suffix('.extract')
        with gzip.open(dest,'rb') as src,tmp.open('wb') as out:
            shutil.copyfileobj(src,out,2**20)
        tmp.replace(txt)
    return txt

def chunks(path):
    n=max(1,path.stat().st_size//(8<<20))
    bounds=_find_chunk_boundaries(str(path),n,EOT.encode())
    return [(str(path),a,b) for a,b in zip(bounds,bounds[1:])]

def text_of(task):
    path,a,b=task
    with open(path,'rb') as stream:
        stream.seek(a)
        return stream.read(b-a).decode('utf-8')

pat=regex.compile(PATTERN)
def counts_of(task):
    return Counter(m.group().encode() for s in text_of(task).split(EOT) for m in pat.finditer(s))

def train_vocab(path):
    target=ROOT/'owt32k.json'
    if target.exists():
        assert len(load_model(target).vocab)==32000
        return
    start=time.monotonic()
    counts=Counter()
    tasks=chunks(path)
    cache=ROOT/'counts'
    cache.mkdir(exist_ok=True)
    def checkpoint(i):
        return cache/f'{i:04d}.json'
    for i in range(0,len(tasks),48):
        name=checkpoint(i)
        if name.exists():
            sub=Counter({bytes.fromhex(k):v for k,v in read(name).items()})
        else:
            sub=Counter()
            with mp.get_context('fork').Pool(WORKERS) as pool:
                for c in pool.imap_unordered(counts_of,tasks[i:i+48]):
                    sub.update(c)
            save(name,{k.hex():v for k,v in sub.items()})
        counts.update(sub)
        print('OWT pretokenize',min(i+48,len(tasks)),'/',len(tasks),'unique',len(counts),flush=True)
    before=time.monotonic()
    print('Training incremental BPE 32000',flush=True)
    result=train_counts(counts,32000,[EOT],variant='incremental')
    assert len(result.vocab)==32000
    end=time.monotonic()
    longest=max((v for v in result.vocab.values() if v!=EOT.encode()),key=len)
    meta=dict(sha256_gz=FILES['train'][1],pretoken_seconds=before-start,bpe_seconds=end-before,
              longest=repr(longest),length=len(longest),merges=len(result.merges),unique=len(counts))
    tmp=ROOT/'owt32k.tmp'
    save_model(tmp,result,special_tokens=[EOT],metadata=meta)
    tmp.replace(target)
    print(meta,flush=True)

def init_encoder(paths):
    global encoders
    encoders=[load_model(path) for path in paths]
    for tok in encoders:
        tok.encode_pretoken=functools.lru_cache(maxsize=65536)(tok.encode_pretoken)

def encode_task(task):
    chunk,outputs=task
    if all(Path(p).exists() for p in outputs):
        return
    text=text_of(chunk)
    for tok,output in zip(encoders,outputs):
        ids=tok.encode(text)
        if tok.decode(ids)!=text:
            raise ValueError('Roundtrip failed')
        tmp=Path(output).with_suffix('.tmp')
        np.asarray(ids,dtype=np.uint16).tofile(tmp)
        tmp.replace(output)

def encode_data(sources):
    from pathlib import Path
    small=ROOT/'owt4096'
    large=ROOT/'owt32000'
    folders=[small,large]
    if all((d/'manifest.json').exists() for d in folders):
        return
    full=load_model(ROOT/'owt32k.json')
    assert len(full.vocab)==32000 and len(full.merges)==31743
    for folder in folders:
        folder.mkdir(exist_ok=True)
    save_model(small/'tokenizer.json',TrainingResult({i:full.vocab[i] for i in range(4096)},full.merges[:3839]),special_tokens=[EOT])
    shutil.copyfile(ROOT/'owt32k.json',large/'tokenizer.json')
    paths=[d/'tokenizer.json' for d in folders]
    manifests=[dict(format='cs336-course-data-v1',vocab_size=n,tokenizer_sha256=file_sha256(p),eos_id=256)
               for n,p in zip([4096,32000],paths)]
    for split,path in sources.items():
        work=ROOT/('pieces_'+split)
        work.mkdir(exist_ok=True)
        tasks=[(c,[work/f'{i:05d}-{j}.bin' for j in range(2)]) for i,c in enumerate(chunks(path))]
        src_hash=file_sha256(path)
        if not all((d/(split+'.meta')).exists() for d in folders):
            start=time.monotonic()
            with mp.get_context('fork').Pool(WORKERS,init_encoder,(paths,)) as pool:
                for i,_ in enumerate(pool.imap_unordered(encode_task,tasks),1):
                    if i%20==0 or i==len(tasks):
                        print('Encode',split,i,'/',len(tasks),flush=True)
            print('Encoding seconds (both vocabularies and roundtrip)',time.monotonic()-start,flush=True)
        for j,d in enumerate(folders):
            dest=d/f'{split}.npy'
            meta=d/(split+'.meta')
            if not meta.exists():
                parts=[t[1][j] for t in tasks]
                count=sum(p.stat().st_size for p in parts)//2
                arr=np.lib.format.open_memmap(dest,mode='w+',dtype=np.uint16,shape=(count,))
                pos=0
                for p in parts:
                    vals=np.fromfile(p,dtype=np.uint16)
                    arr[pos:pos+len(vals)]=vals
                    pos+=len(vals)
                assert pos==count
                arr.flush()
                del arr
                save(meta,dict(tokens=count,dtype='uint16',sha256=file_sha256(dest),source_sha256=src_hash))
            manifests[j][split]=read(meta)
            assert manifests[j][split]['source_sha256']==src_hash
            for task in tasks:
                task[1][j].unlink(missing_ok=True)
    for d,m in zip(folders,manifests):
        save(d/'manifest.json',m)

def comparison(valid):
    from lab_tools.prepare import documents
    from itertools import islice
    tiny=Path('var/tinystories_raw/TinyStoriesV2-GPT4-valid.txt')
    tests={}
    for label,path in [('TS',tiny),('OWT',valid)]:
        docs=list(islice((x for x in documents(path) if x.removesuffix(EOT).strip()),10))
        assert len(docs)==10
        for name,vocab in [('TS10k',Path('var/m1_optional/tinystories_10k_full/tokenizer.json')),('OWT32k',ROOT/'owt32k.json')]:
            tok=load_model(vocab)
            start=time.perf_counter()
            seq=[tok.encode(x) for x in docs]
            sec=time.perf_counter()-start
            assert all(tok.decode(s)==x for x,s in zip(docs,seq))
            size=sum(len(x.encode()) for x in docs)
            count=sum(map(len,seq))
            tests[label+'_'+name]=dict(bytes=size,tokens=count,bytes_per_token=size/count,
                                        bytes_per_second=size/sec,seconds_for_1TB=1e12*sec/size)
    save(ROOT/'compression.json',tests)

def prepare_owt():
    sources={s:download(s) for s in FILES}
    train_vocab(sources['train'])
    comparison(sources['valid'])
    encode_data(sources)

def run_one(name,data,cfg,allow_divergence=False):
    import torch
    from lab_tools.train import run,source_digest
    from lab_tools.submission import validate_run
    from lab_tools.configuration import load_config,resolved_config
    from lab_tools.generate import run as sample
    path=ROOT/name
    config=ROOT/(name+'.json')
    if config.exists() and read(config)!=cfg:
        raise ValueError('Changed experiment config: '+name)
    save(config,cfg)
    print('\n===',name,'===',flush=True)
    if (path/'failure.json').exists() and read(path/'failure.json')['status']=='diverged' and allow_divergence:
        print('Recorded divergence:',name)
        return None
    if not (path/'summary.json').exists():
        last=path/'last.pt'
        if path.exists() and any(path.iterdir()) and not last.exists():
            path.rename(ROOT/(name+'-incomplete-'+str(time.time_ns())))
        try:
            run(config,data,path,'cuda',resume=last if last.exists() else None)
        except FloatingPointError as exc:
            if not allow_divergence:
                raise
            if not (path/'failure.json').exists():
                save(path/'failure.json',dict(status='diverged',reason=str(exc)))
            print(name,'nonfinite loss:',exc,flush=True)
            return None
    summary,resolved,provenance=validate_run(path)
    assert resolved==resolved_config(*load_config(config,4096))
    assert provenance['data_identity']==file_sha256(data/'manifest.json')
    assert provenance['code_sha256']==source_digest()
    if name in ('base','owt') and not (path/'sample.json').exists():
        record=sample(path/'last.pt',data,'Once upon a time',path/'sample.json','cuda',256,1.0,.9,42)
        assert len(record['continuation_ids'])==256 or record['continuation_ids'][-1]==256
    print('validated',name,summary['step'],summary['val_loss'],flush=True)
    return summary['val_loss']

def ablations():
    from lab_tools.plot import plot
    import copy
    config=read(Path('var/m4_tinystories/config.json'))
    def variant(lr=.001,**kw):
        c=copy.deepcopy(config)
        c['training'].update(max_lr=lr,min_lr=lr/10,eval_every=50,save_every=50)
        c['model'].update(kw)
        return c
    results={}
    for name,lr in [('base',.001),('base_low',.0003),('base_high',.003)]:
        results[name]=run_one(name,TS,variant(lr),name!='base')
    best=min((k for k in results if results[k] is not None),key=results.get)
    rate=read(ROOT/(best+'.json'))['training']['max_lr']
    for name,lr in [('no_norm',rate),('no_norm_03',rate*.3),('no_norm_01',rate*.1)]:
        results[name]=run_one(name,TS,variant(lr,use_norm=False),True)
    results['post_norm']=run_one('post_norm',TS,variant(post_norm=True))
    results['silu']=run_one('silu',TS,variant(ffn_type='silu',d_ff=1024))
    for title,names in [('lr',['base','base_low','base_high']),('rmsnorm',[best,'no_norm','no_norm_03','no_norm_01']),
                        ('postnorm',['base','post_norm']),('ffn',['base','silu'])]:
        paths=[ROOT/k for k in names if (ROOT/k/'metrics.jsonl').is_file()]
        plot(paths,ROOT/(title+'.svg'))
    save(ROOT/'ablations.json',dict(reference=best,lr=rate,final_val_loss=results))
    print('ABLATIONS FINISHED',results,flush=True)

def language():
    from lab_tools.plot import plot
    owt=run_one('owt',ROOT/'owt4096',read(ROOT/'base.json'))
    plot([ROOT/'base',ROOT/'owt'],ROOT/'owt.svg')
    result=read(ROOT/'ablations.json')
    result.update(owt=owt,owt_tokenizer=read(ROOT/'owt32k.json')['metadata'])
    save(ROOT/'results.json',result)
    print('ALL FINISHED',json.dumps(result,indent=2),flush=True)

def main():
    if len(sys.argv)==2 and sys.argv[1]=='--prepare':
        prepare_owt()
        return
    import fcntl
    ROOT.mkdir(parents=True,exist_ok=True)
    lock=(ROOT/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=dict(owt=FILES,url=URL,runner=file_sha256(Path(__file__)),
              base=file_sha256(Path('var/m4_tinystories/config.json')),
              variants='3 baseline LR trials, no RMSNorm at best LR x [1,.3,.1], post-norm, SiLU 1024, OWT',
              budget='500 x 8192; seed 42 FP32; select lowest final TinyStories validation loss among 3 rates',
              criteria='Stop at 500 or nonfinite loss. Compare post-norm, SiLU and OWT against 0.001 base.')
    plan=json.loads(json.dumps(plan))
    if (ROOT/'plan.json').exists() and plan!=read(ROOT/'plan.json'):
        raise RuntimeError('Plan changed, inspect previous run first.')
    save(ROOT/'plan.json',plan)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA not available')
    print(torch.cuda.get_device_name(),flush=True)
    ablations()
    subprocess.run([sys.executable,'-u',__file__,'--prepare'],check=True)
    language()

if __name__=='__main__':
    main()
