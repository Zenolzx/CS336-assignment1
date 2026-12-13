"""Tang/Song controlled training and evaluation. Run from the repository root."""
import argparse
import json
import math
import random
import re
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F

root = Path(__file__).resolve().parent
base = root / "tangsong20"
data = base / "data"
sys.path.insert(0, str(root.parents[1]))
sys.path.append(str(root/"p1/lib"))
from opencc import OpenCC
from lab_tools.train import seed_all, source_digest
from training_lab_code.checkpoint import read_checkpoint, save_checkpoint, restore_rng
from training_lab_code.optimizer import AdamW, clip_gradients, cosine_schedule
from transformer_lab_code.model import TransformerLM
from tokenizer_lab_code.storage import file_sha256, write_json

parser = argparse.ArgumentParser()
parser.add_argument("--pilot", action="store_true")
parser.add_argument("--resume", type=Path)
parser.add_argument("--sample", type=Path)
parser.add_argument("--form", choices=["54","74","58","78"], default="74")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()
forms = ["54","74","58","78"]
tags = ["<"+f+">" for f in forms]+["<PAIR5>","<PAIR7>"]
chars = json.loads((data/"tokenizer.json").read_text())["vocab"] + tags
ids = {c:i for i,c in enumerate(chars)}
han = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
comma, period = ids["，"], ids["。"]
cc = OpenCC("t2s")
book = json.loads((root/"p1/rhyme.json").read_text())["平水韵"]
tones = [set("".join(group)) for group in book]
rhyme = [set(c) for c in book[0]]
simple = [cc.convert(c) if han.fullmatch(c) else "" for c in chars]
members = [{j for j,g in enumerate(rhyme) if c in g} for c in simple]
allowed = torch.tensor([[c in group for c in simple] for group in tones], device="cuda")
rhyming = torch.tensor([[c in group for c in simple] for group in rhyme], device="cuda")
canon = torch.tensor([ord(c) if len(c)==1 else -1 for c in simple], device="cuda")
assert len(rhyme)==30 and min(rhyming.sum(1))>=5
# 0 = level, 1 = oblique. Two cycles, with optional first-line rhyme.
patterns = ["11001","00110","00011","11100"]
def meter(form, variant):
    width, count = map(int, form)
    order = [[0,1,2,3],[2,3,0,1],[3,1,2,3],[1,3,0,1]][variant]
    order = order + [0,1,2,3] if variant%2==0 else order + [2,3,0,1]
    return [(("00" if i in (0,3) else "11") if width==7 else "")+patterns[i] for i in order[:count]]

def encode(text):
    return [ids.get(c,1) for c in text]

def corpus(split):
    pools={f:[] for f in forms}
    for poem in (data/(split+".txt")).read_text().splitlines():
        parts=[x for x in re.split("[，。！？；]",poem) if x]
        if len(parts) not in (4,8):
            continue
        width=len(parts[0])
        if width not in (5,7) or any(len(x)!=width or not all(map(han.fullmatch,x)) for x in parts):
            continue
        form=str(width)+str(len(parts))
        row=[ids["<"+form+">"]]
        for i,line in enumerate(parts):
            row.extend(encode(line))
            row.append(period if i%2 else comma)
        row.append(0)
        if 1 not in row:
            pools[form].append(row)
    return {f:torch.tensor(rows,device="cuda") for f,rows in pools.items()}

def loss(pool,form,task,step,valid=False):
    width=int(form[0])
    rows=pool[form]
    if valid:
        batch=rows[:64]
    else:
        batch=rows[torch.randint(len(rows),(64,),device="cuda")]
    offset=1+step*(width+1)
    if task=="pair":
        batch=batch[:,offset:offset+2*(width+1)]
        tag=torch.full_like(batch[:,:1],ids[f"<PAIR{width}>"])
        batch=torch.cat([tag,batch],dim=1)
        offset=1
    with torch.autocast("cuda",dtype=torch.bfloat16):
        logits=model(batch[:,:-1])
        targets=batch[:,1:]
        if task!="whole":
            first=offset+width
            logits=logits[:,first:first+width]
            targets=targets[:,first:first+width]
        return F.cross_entropy(logits.flatten(0,1),targets.flatten())

@torch.no_grad()
def validate():
    model.eval()
    result={}
    for f in forms:
        result[f]=loss(valid,f,"whole",0,True).item()
        if f.endswith("8"):
            for task in ("pair","context"):
                result[f+task]=sum(loss(valid,f,task,i,True).item() for i in (2,4))/2
    model.train()
    return result

def train(stage, steps, peak):
    path=folder/(stage+".pt")
    opt=AdamW(model.parameters(),lr=peak)
    history=[]
    begin=0
    if path.exists():
        state=read_checkpoint(path)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        restore_rng(state["rng"])
        history=state["extra"]["history"]
        begin=state["iteration"]
        del state
    if begin==steps:
        return
    clock=time.monotonic()
    if begin==0:
        history.append(dict(step=0,valid=validate()))
    for i in range(begin,steps):
        form=forms[i%4]
        task="whole"
        if stage=="P4":
            form=forms[(i//2)%4]
            if i%2:
                form=forms[2+(i//2)%2]
                task="pair" if (i//4)%2==0 else "context"
        lr=cosine_schedule(i,peak,peak/10,min(100,steps//10),steps)
        for group in opt.param_groups:
            group["lr"]=lr
        opt.zero_grad()
        value=loss(training,form,task,random.choice([2,4]))
        if not torch.isfinite(value):
            raise FloatingPointError(i)
        value.backward()
        clip_gradients(model.parameters(),1.0)
        opt.step()
        if (i+1)%200==0 or i+1==steps:
            scores=validate()
            history.append(dict(step=i+1,valid=scores,lr=lr))
            save_checkpoint(model,opt,i+1,path,history=history,config=model.config_dict(),stage=stage)
            write_json(folder/(stage+".json"),history)
            print(stage,i+1,round(time.monotonic()-clock,1),"s",scores,flush=True)

def draw(logits,rng):
    p,order=(logits.float()/0.8).softmax(-1).sort(descending=True)
    p.masked_fill_(p.cumsum(-1)-p>=0.9,0)
    return order.gather(1,torch.multinomial(p,1,generator=rng))

@torch.inference_mode()
def generate(form,strict,size,seed):
    model.eval()
    rng=torch.Generator(device="cuda").manual_seed(seed)
    x=torch.full((size,1),ids["<"+form+">"],device="cuda")
    def forward(mask=None):
        nonlocal x
        logits=model(x)[:,-1]
        logits[:,8192:]=-torch.inf
        if mask is not None:
            logits.masked_fill_(~mask,-torch.inf)
        token=draw(logits,rng)
        x=torch.cat([x,token],dim=1)
        return token[:,0]
    if strict:
        indices=torch.arange(size,device="cuda")%4
        group=torch.full((size,),-1,device="cuda",dtype=torch.long)
        used=torch.zeros_like(rhyming[:1]).expand(size,-1).clone()
        templates=torch.tensor([[[int(c) for c in line] for line in meter(form,v)] for v in range(4)],device="cuda")[indices]
        for line in range(int(form[1])):
            for j in range(int(form[0])):
                mask=allowed[templates[:,line,j]]
                if j==int(form[0])-1 and (line%2 or line==0):
                    needs=templates[:,line,j]==0
                    mask=torch.where((group>=0)[:,None],rhyming[group]&~used,mask)
                    token=forward(mask)
                    choose=rhyming[:,token].T.int().argmax(1)
                    group=torch.where(needs & (group<0),choose,group)
                    used |= needs[:,None] & (canon[token,None]==canon[None,:])
                else:
                    forward(mask)
            x=torch.cat([x,torch.full_like(x[:,:1],period if line%2 else comma)],dim=1)
        x=torch.cat([x,torch.zeros_like(x[:,:1])],dim=1)
    else:
        for _ in range(96):
            forward()
            if (x==0).any(1).all():
                break
    for row in x[:,1:].tolist():
        end=row.index(0) if 0 in row else len(row)
        yield row[:end],0 in row

def score(row,ended,form):
    w,n=map(int,form)
    lines=[row[i:i+w] for i in range(0,len(row),w+1)]
    ok=ended and len(row)==n*(w+1) and all(
        row[i*(w+1)+w]==(period if i%2 else comma) and all(simple[c] for c in line)
        for i,line in enumerate(lines))
    result=dict(text="".join(chars[c] for c in row),form=form,structure=ok,meter=False)
    if ok:
        for v in range(4):
            feet=[line[-1] for i,line in enumerate(lines) if i%2 or (i==0 and v>=2)]
            if len(set(simple[c] for c in feet))<len(feet) or not set.intersection(*(members[c] for c in feet)):
                continue
            if all(simple[c] in tones[int(t)] for line,pat in zip(lines,meter(form,v))
                   for c,t in zip(line,pat)):
                result["meter"]=True
                break
    return result

def evaluate(stage):
    rows=[]
    for f in forms:
        for i in range(1 if args.pilot else 4):
            for row,end in generate(f,stage=="P7",4 if args.pilot else 16,336+i):
                rows.append(score(row,end,f))
        a=[r for r in rows if r["form"]==f]
        print(stage,f,len(a),sum(r["structure"] for r in a),sum(r["meter"] for r in a),flush=True)
    write_json(folder/(stage+"-samples.json"),rows)
    if stage=="P7":
        assert all(r["meter"] for r in rows)
    model.train()


@torch.inference_mode()
def couplets(stage):
    import jieba.posseg as pos
    def labels(text):
        return [w.flag[0] for w in pos.cut(cc.convert(text)) for _ in w.word]
    model.eval()
    rows=[]
    for form in ("58","78"):
        w=int(form[0])
        for line in (2,4):
            offset=1+line*(w+1)
            source=valid[form][:16 if args.pilot else 256,offset:offset+2*(w+1)]
            prompt=source[:,:w+1]
            x=torch.cat([torch.full_like(prompt[:,:1],ids[f"<PAIR{w}>"]),prompt],1)
            for _ in range(w):
                logits=model(x)[:,-1]
                logits[:,8192:]=-torch.inf
                x=torch.cat([x,logits.argmax(-1,keepdim=True)],1)
            for original,pred in zip(source.tolist(),x[:,-w:].tolist()):
                upper="".join(chars[c] for c in original[:w])
                lower="".join(chars[c] for c in pred)
                ref="".join(chars[c] for c in original[w+1:-1])
                a,b=labels(upper),labels(lower)
                ok=all(simple[c] for c in pred) and len(a)==len(b)==w
                aligned=sum(x==y and x!="x" for x,y in zip(a,b)) if ok else 0
                rows.append(dict(upper=upper,lower=lower,reference=ref,pos=aligned/w,
                                 valid=ok,copy=upper==lower,exact=lower==ref))
    write_json(folder/(stage+"-pairs.json"),rows)
    print(stage,"pairs",len(rows),{k:round(sum(r[k] for r in rows)/len(rows),4)
                                  for k in ("pos","valid","copy","exact")},flush=True)
    model.train()

seed_all(42)
started=time.monotonic()
if args.sample:
    saved=read_checkpoint(args.sample/"P4.pt")
    model=TransformerLM(**saved["extra"]["config"],device="cuda")
    model.load_state_dict(saved["model"])
    for row,end in generate(args.form,True,4,args.seed):
        print(score(row,end,args.form)["text"])
    sys.exit()

folder=args.resume or Path(tempfile.mkdtemp(prefix="pilot-" if args.pilot else "full-",dir=root/"p247"))
print(folder,flush=True)
ckpt=base/"main/last.pt"
plan=dict(seed=42,steps=[16,16] if args.pilot else [2400,1200],source=source_digest(),
          hashes={f.name:file_sha256(f) for f in [Path(__file__),ckpt,data/"train.txt",data/"valid.txt",data/"tokenizer.json",root/"p1/rhyme.json"]})
if args.resume:
    assert json.loads((folder/"plan.json").read_text())==plan
else:
    write_json(folder/"plan.json",plan)
    write_json(folder/"vocab.json",chars)
saved=read_checkpoint(ckpt)
assert saved["iteration"]==10000
config=dict(saved["extra"]["config"]["model"],vocab_size=len(chars))
model=TransformerLM(**config,device="cuda")
state=model.state_dict()
for name,weight in saved["model"].items():
    state[name][:len(weight)].copy_(weight)
del saved
training=corpus("train")
valid=corpus("valid")
counts={k:{f:len(t) for f,t in pool.items()} for k,pool in [("train",training),("valid",valid)]}
print(counts,flush=True)
write_json(folder/"counts.json",counts)
train("P2",plan["steps"][0],0.0002)
evaluate("P2")
couplets("P2")
train("P4",plan["steps"][1],0.00008)
evaluate("P4")
couplets("P4")
evaluate("P7")
print(folder,"seconds",round(time.monotonic()-started,1))
