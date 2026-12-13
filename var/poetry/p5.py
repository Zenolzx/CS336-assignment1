"""P5 conditional training and evaluation. Run from the repository root."""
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


import statistics
from collections import Counter
from functools import lru_cache

parent=root/"p247/full-cbow68yx"
work=root/"p5"
parser=argparse.ArgumentParser()
parser.add_argument("--pilot",action="store_true")
parser.add_argument("--resume",type=Path)
parser.add_argument("--sample",type=Path)
parser.add_argument("--form",choices=["54","74","58","78"],default="78")
parser.add_argument("--seed",type=int,default=336)
parser.add_argument("--images",nargs="+",default=["孤舟","明月","归雁"])
parser.add_argument("--season",default="秋")
parser.add_argument("--theme",default="思乡")
parser.add_argument("--mood",default="愁")
parser.add_argument("--penalty",type=float,default=1.15)
args=parser.parse_args()
if not 1 <= args.penalty <= 2:
    parser.error("penalty must be in [1,2]")
forms=["54","74","58","78"]
images="""孤舟 扁舟 轻舟 渔舟 归舟 客舟 小舟 孤帆 归帆 片帆 寒江 长江 江水 江南 江上 江头 江湖 江山 江月 海棠 东风 西风 春风 秋风 北风 南风 清风 微风 风雨 秋雨 春雨 细雨 夜雨 暮雨 斜阳 夕阳 落日 残阳 晚霞 明月 皓月 残月 孤月 清月 月明 月色 月光 星河 银河 北斗 长夜 夜深 寒灯 孤灯 灯火 烟雨 烟波 寒烟 白云 青云 浮云 暮云 青山 远山 空山 高山 南山 千山 山色 山水 山中 山林 幽谷 清泉 流水 春水 秋水 碧水 湖水 西湖 溪水 松风 松树 松竹 翠竹 竹林 杨柳 垂柳 柳色 桃花 杏花 梨花 落花 梅花 寒梅 黄花 菊花 莲花 荷花 芦花 红叶 落叶 梧桐 芳草 春草 归雁 孤雁 孤鸿 鸿雁 白鹭 沙鸥 黄鹂 杜鹃 子规 猿声 寒蝉 飞鸟 啼鸟 燕子 明镜 白发 故人 亲友 游子 行人 归人 故园 故乡 乡关 乡心 归心 乡愁 客愁 长亭 古寺 钟声 玉笛 牧笛 琴声 美酒 浊酒 酒杯 孤城 边城 长安 洛阳 阳关 玉门 黄河 大漠 关山 沙场 烽火 铁马 长城 白雪 飞雪 冰雪 寒霜 秋霜 白露 青天 碧空 天涯 海角 高楼 危楼 柴门 茅屋 田园 渔翁 渔歌""".split()
rules=[
 {"春":"春 桃花 杏花 杨柳", "夏":"夏 荷花 暑 蝉", "秋":"秋 霜 菊 红叶 雁", "冬":"冬 雪 冰 寒梅"},
 {"思乡":"故园 故乡 乡 归心 归梦 归雁 客愁 游子", "送别":"送 别 离 分手 长亭 故人",
  "山水":"山 水 泉 溪 峰 湖 林", "边塞":"塞 关山 兵 戍 征 战 烽 胡", "隐逸":"隐 闲 田园 茅 柴门 渔 樵"},
 {"愁":"愁 悲 恨 泪 孤 寂 伤 怨", "喜":"喜 乐 欢 笑 欣", "闲":"闲 静 幽 淡 清 游", "豪":"壮 豪 剑 雄 气吞"}]
labels=[args.season,args.theme,args.mood]
for tag,rule in zip(labels,rules):
    if tag not in rule and tag!="-":
        parser.error(str(list(rule)))
chars=json.loads((parent/"vocab.json").read_text())+["<blank>","<body>"]+["<"+t+">" for rule in rules for t in rule]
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

blank=ids["<blank>"]
normalize=str.maketrans({c:v for c,v in zip(chars,simple) if len(c)==1 and v})
mapping={}
for c,v in enumerate(simple):
    if v:
        mapping.setdefault(v,c)
images=sorted(set(x for x in images if all(c in mapping for c in x)))
if len(args.images)>3 or not set(args.images)<=set(images):
    parser.error("choose 1-3 images from "+str(images))
image_set=set(images)
def classify(text,rule):
    hits={k:sum(text.count(w) for w in words.split()) for k,words in rule.items()}
    best=max(hits.values())
    return max(hits,key=hits.get) if best and list(hits.values()).count(best)==1 else "-"

def prefix(form,attrs,keys):
    row=[ids["<"+form+">"]]+[ids.get("<"+t+">",blank) for t in attrs]
    row.extend(mapping[c] for key in keys for c in key)
    return row+[blank]*(10-len(row))+[ids["<body>"]]

def prepare(split):
    pools={f:[] for f in forms}
    for poem in (data/(split+".txt")).read_text().splitlines():
        lines=[x for x in re.split("[，。！？；]",poem) if x]
        if len(lines) not in (4,8):
            continue
        width=len(lines[0])
        if width not in (5,7) or any(len(x)!=width or any(not simple[ids.get(c,1)] for c in x) for x in lines):
            continue
        form=str(width)+str(len(lines))
        text="".join(x+("。" if i%2 else "，") for i,x in enumerate(lines))
        norm=text.translate(normalize)
        keys=sorted({norm[i:i+2] for i in range(len(norm)-1)} & image_set)
        attrs=[classify(norm,r) for r in rules]
        pools[form].append((encode(text)+[0],keys,attrs))
    return pools

def batch_loss(rows,form,stage,validation=False):
    samples=[]
    for body,keys,attrs in rows:
        if validation:
            chosen=keys[:3]
        else:
            chosen=random.sample(keys,random.randint(1,min(3,len(keys)))) if keys and random.random()>=0.15 else []
        if stage=="A":
            attrs=["-"]*3
        elif not validation:
            attrs=[a if random.random()>=0.2 else "-" for a in attrs]
        samples.append(prefix(form,attrs,chosen)+body)
    x=torch.tensor(samples,device="cuda")
    with torch.autocast("cuda",dtype=torch.bfloat16):
        logits=model(x[:,:-1])[:,10:]
        return F.cross_entropy(logits.flatten(0,1),x[:,11:].flatten())

@torch.no_grad()
def validate(stage):
    model.eval()
    result={f:batch_loss(valid[f][:64],f,stage,True).item() for f in forms}
    model.train()
    return result

def fit(stage,steps,peak):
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
    if not history:
        history=[dict(step=0,valid=validate(stage))]
    eligible={f:[r for r in rows if (r[1] if stage=="A" else any(t!="-" for t in r[2]))] for f,rows in train.items()}
    print(stage,"eligible",{f:len(a) for f,a in eligible.items()},flush=True)
    for i in range(begin,steps):
        form=forms[i%4]
        rows=random.choices(eligible[form],k=48)+random.choices(train[form],k=16)
        opt.zero_grad()
        opt.param_groups[0]["lr"]=cosine_schedule(i,peak,peak/10,min(100,steps//10),steps)
        loss=batch_loss(rows,form,stage)
        if not torch.isfinite(loss):
            raise FloatingPointError(i)
        loss.backward()
        clip_gradients(model.parameters(),1.0)
        opt.step()
        if (i+1)%200==0 or i+1==steps:
            history.append(dict(step=i+1,valid=validate(stage)))
            save_checkpoint(model,opt,i+1,path,history=history,config=model.config_dict())
            write_json(folder/(stage+".json"),history)
            print(stage,history[-1],round(time.monotonic()-start,1),flush=True)

def draw(logits,rng):
    p,order=(logits.float()/0.8).softmax(-1).sort(descending=True)
    p.masked_fill_(p.cumsum(-1)-p>=0.9,0)
    return order.gather(1,torch.multinomial(p,1,generator=rng))

@torch.inference_mode()
def generate(form,attrs,keys,size,seed,penalty):
    model.eval()
    rng=torch.Generator(device="cuda").manual_seed(seed)
    x=torch.tensor([prefix(form,attrs,keys)]*size,device="cuda")
    def forward(mask=None):
        nonlocal x
        logits=model(x)[:,-1]
        seen=x[:,11:]
        if seen.shape[1]:
            values=logits.gather(1,seen)
            logits.scatter_(1,seen,torch.where(values>0,values/penalty,values*penalty))
        if mask is not None:
            logits.masked_fill_(~mask,-torch.inf)
        token=draw(logits,rng)
        x=torch.cat([x,token],dim=1)
        return token[:,0]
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
    return x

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


@torch.inference_mode()
def logprob(x):
    logits=model(x[:,:-1])[:,10:]
    return -F.cross_entropy(logits.transpose(1,2),x[:,11:],reduction="none").mean(1)

def repeat(text):
    grams=[text[i:i+2] for i in range(len(text)-1)]
    return 1-len(set(grams))/len(grams)

@torch.inference_mode()
def rank(form,attrs,keys,seed,penalty,n):
    x=generate(form,attrs,keys,n,seed,penalty)
    w,m=map(int,form)
    lp=logprob(x)
    swapped=x.clone()
    swapped[:,11:-1]=x[:,11:-1].reshape(n,m//2,-1).flip(1).reshape(n,-1)
    coherence=torch.sigmoid((lp-logprob(swapped))*5)
    fluency=torch.sigmoid(4+lp)
    results=[]
    for i,row in enumerate(x[:,11:-1].tolist()):
        record=score(row,True,form)
        assert record["meter"]
        norm=record["text"].translate(normalize)
        lines=norm[:-1].replace("。","，").split("，")
        body="".join(lines)
        hit=[k for k in keys if k in norm]
        actual=[classify(norm,r) for r in rules]
        checks=[a==b for a,b in zip(attrs,actual) if a!="-"]
        attr=statistics.mean(checks) if checks else 0
        diversity=1-min(1,1-len(set(body))/len(body)+3*repeat(body))
        parts=dict(images=len(hit)/len(keys),attributes=attr,fluency=fluency[i].item(),
                   order=coherence[i].item(),diversity=diversity)
        total=sum(parts[k]*weight for k,weight in weights.items())
        results.append(dict(**record,index=i,hit=hit,labels=actual,parts=parts,total=total))
    return sorted(results,key=lambda r:-r["total"])

weights=dict(images=.35,attributes=.2,fluency=.2,order=.1,diversity=.15)
def evaluate(stage,penalty):
    n=8 if args.pilot else 64
    attrs=["-"]*3 if stage=="A" else labels
    result=rank(args.form,attrs,args.images,args.seed,penalty,n)
    write_json(output/(stage+"-all.json"),result)
    unique={}
    for row in result:
        unique.setdefault(row["text"],row)
    top=list(unique.values())[:3]
    write_json(output/(stage+"-top3.json"),top)
    print(stage,"mean",{k:round(statistics.mean(r["parts"][k] for r in result),4) for k in weights},
          "all images",sum(len(r["hit"])==len(args.images) for r in result),"/",n,flush=True)
    for r in top:
        print(round(r["total"],4),r["hit"],r["text"],flush=True)

start=time.monotonic()
seed_all(42)
work.mkdir(exist_ok=True)
folder=args.resume or args.sample or Path(tempfile.mkdtemp(prefix="pilot-" if args.pilot else "full-",dir=work))
output=Path(tempfile.mkdtemp(prefix="sample-",dir=folder)) if args.sample else folder
print(output,flush=True)
request=dict(form=args.form,images=args.images,attrs=labels,seed=args.seed,penalty=args.penalty,weights=weights)
plan=dict(seed=42,steps=[16,16] if args.pilot else [2000,1600],request=request,
          source=source_digest(),hashes={p.name:file_sha256(p) for p in
          [parent/"P4.pt",parent/"vocab.json",data/"train.txt",data/"valid.txt",root/"p1/rhyme.json",Path(__file__)]})
if args.sample or args.resume:
    previous=json.loads((folder/"plan.json").read_text())
    assert previous["hashes"]==plan["hashes"] and previous["source"]==plan["source"]
    if args.resume:
        plan=previous
        args.pilot=plan["steps"][0]==16
        req=plan["request"]
        args.form,args.images,labels,args.seed,args.penalty=[req[k] for k in ("form","images","attrs","seed","penalty")]
else:
    write_json(folder/"plan.json",plan)
    write_json(folder/"images.json",images)
    write_json(folder/"rules.json",rules)
    write_json(folder/"vocab.json",chars)
if args.sample:
    write_json(output/"request.json",request)
    saved=read_checkpoint(folder/"B.pt")
    assert saved["iteration"]==previous["steps"][1]
else:
    saved=read_checkpoint(parent/"P4.pt")
    assert saved["iteration"]==1200
config=dict(saved["extra"]["config"],vocab_size=len(chars))
model=TransformerLM(**config,device="cuda")
state=model.state_dict()
for name,weight in saved["model"].items():
    state[name][:len(weight)].copy_(weight)
del saved
if not args.sample:
    train=prepare("train")
    valid=prepare("valid")
    counts={f:dict(total=len(rows),images=sum(bool(r[1]) for r in rows),
                   attrs=sum(any(a!="-" for a in r[2]) for r in rows)) for f,rows in train.items()}
    print(len(images),counts,flush=True)
    write_json(folder/"counts.json",counts)
    fit("A",plan["steps"][0],0.00015)
    evaluate("A",1.0)
    fit("B",plan["steps"][1],0.00008)
    evaluate("B",1.0)
evaluate("D",args.penalty)
print(output,"seconds",round(time.monotonic()-start,1))
