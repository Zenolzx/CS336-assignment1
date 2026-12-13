import sys, json, time, re, random, math, tempfile, argparse, warnings
from collections import Counter, defaultdict
from pathlib import Path
from itertools import combinations
from statistics import mean
import numpy as np
import torch

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parents[2]))
sys.path.append(str(root / "lib"))
import pydivsufsort as sa
from opencc import OpenCC
with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)
    import jieba.posseg as pos
from training_lab_code.data import Dataset
from training_lab_code.checkpoint import read_checkpoint
from tokenizer_lab_code.storage import file_sha256
from transformer_lab_code.model import TransformerLM

parser = argparse.ArgumentParser()
parser.add_argument("--pilot", action="store_true")
args = parser.parse_args()
start = time.monotonic()
out = Path(tempfile.mkdtemp(prefix="pilot-" if args.pilot else "full-", dir=root))
print(out, flush=True)
base = root.parent / "tangsong20"
data = base / "data"
dataset = Dataset(data)
checkpoint = base / "main/last.pt"
saved = read_checkpoint(checkpoint)
assert saved["iteration"] == 10000 and saved["extra"]["data_identity"] == dataset.identity
vocab = json.loads(dataset.tokenizer_path.read_text())["vocab"]
ids = {c:i for i,c in enumerate(vocab)}
model = TransformerLM(**saved["extra"]["config"]["model"], device="cuda")
model.load_state_dict(saved["model"])
model.eval()
del saved
def save(name, obj):
    (out/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2))

save("protocol.json", dict(seed=336, batch=32, temperature=0.8, top_p=0.9, max_new=96,
    hashes={f.name:file_sha256(f) for f in [checkpoint, data/"train.txt", data/"test.txt",
    dataset.tokenizer_path, root/"rhyme.json", Path(__file__)]}))
han = r"[\u3400-\u4dbf\u4e00-\u9fff]"
def clean(text):
    return "".join(re.findall(han,text))

def lines(text):
    return [part for part in re.split("[，。！？；]",text) if part]

pools = {5:{}, 7:{}}
test = (data/"test.txt").read_text().splitlines()
random.Random(336).shuffle(test)
for poem in test:
    parts = lines(poem)
    if len(parts) not in (4,8):
        continue
    k = len(parts[0])
    prompt = parts[0]+"，"
    if k in pools and poem.startswith(prompt) and all(c in ids for c in prompt):
        if all(len(x)==k and clean(x)==x for x in parts):
            pools[k].setdefault(prompt, poem)

@torch.inference_mode()
def sample(prompts, seed):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.tensor([[ids[c] for c in p] for p in prompts],device="cuda")
    done = torch.zeros(len(prompts),dtype=torch.bool,device="cuda")
    for _ in range(96):
        prob = (model(x)[:,-1].float()/0.8).softmax(-1)
        prob, order = prob.sort(descending=True)
        prob.masked_fill_(prob.cumsum(-1)-prob >= 0.9,0)
        token = order.gather(1, torch.multinomial(prob,1,generator=rng))
        x = torch.cat([x,token],dim=1)
        done |= token[:,0]==0
        if done.all():
            break
    for seq in x.tolist():
        end = seq.index(0) if 0 in seq else len(seq)
        yield "".join(vocab[i] for i in seq[:end]), 0 in seq

n = 32 if args.pilot else 500
rows = []
with (out/"poems.jsonl").open("w") as f:
    for k,pool in pools.items():
        print("pool", k, len(pool),flush=True)
        assert len(pool)>=500
        prompts=list(pool)[:n]
        for offset in range(0,n,32):
            batch=prompts[offset:offset+32]
            for prompt,(text,stopped) in zip(batch,sample(batch,336+k*1000+offset),strict=True):
                row=dict(width=k,prompt=prompt,generated=text,reference=pool[prompt],
                         eos=stopped)
                rows.append(row)
                print(json.dumps(row,ensure_ascii=False),file=f)
            f.flush()
            print("generated",len(rows),round(time.monotonic()-start,1),flush=True)

cc=OpenCC("t2s")
groups=defaultdict(set)
book=json.loads((root/"rhyme.json").read_text())["平水韵"]
for i,chars in enumerate(book[0]+book[1]):
    for c in chars:
        groups[c].add(i)
assert len(book[0])==30 and len(book[1])==76
images="月 日 星 云 雪 雨 霜 风 露 烟 霞 雁 鸿 鹤 鸥 鸦 蝉 猿 马 蝶 柳 梅 竹 松 菊 兰 桃 莲 荷 芦 枫 花 草 树 叶 山 峰 江 海 河 湖 水 溪 泉 舟 帆 灯 烛 钟 酒 笛 琴 楼 城 桥 亭 塔".split()
save("images.json",images)
variants={cc.convert(c):c for c in images}
for c in set(vocab):
    if len(c)==1 and cc.convert(c) in images:
        variants[c]=cc.convert(c)
rx=re.compile("["+"".join(variants)+"]")
def motifs(text):
    return sorted({variants[c] for c in rx.findall(text)})

freq=Counter()
pairs=Counter()
train=(data/"train.txt").read_text().splitlines()
corpus=[]
for poem in train:
    tags=motifs(poem)
    freq.update(tags)
    pairs.update(combinations(tags,2))
    corpus.append(clean(poem))
raw="\n".join(corpus).encode()
del corpus
index=sa.divsufsort(raw)
print("index ready",round(time.monotonic()-start,1),flush=True)

def longest(text):
    best=""
    for i in range(len(text)):
        if len(text)-i<=len(best):
            break
        for j in range(i+len(best)+1,len(text)+1):
            term=text[i:j]
            if not sa.sa_search(raw,index,term.encode())[0]:
                break
            best=term
    return best

def tags(line):
    return [word.flag[0] for word in pos.cut(cc.convert(line)) for _ in word.word]

def score(text,k,eos):
    parts=lines(text)
    aligned=all(len(x)==k and clean(x)==x for x in parts)
    good=aligned and eos and text.endswith(("。","！","？"))
    r=dict(width=k,hold=eos and aligned and len(parts)>=2, four=good and len(parts)==4,
           eight=good and len(parts)==8,eos=eos)
    feet=[cc.convert(x[-1]) for x in parts[1::2]]
    if len(feet)>=2 and all(re.fullmatch(han,c) for c in feet):
        r["repeat_rhyme"]=len(set(feet))<len(feet)
        r["covered"]=all(groups[c] for c in feet)
        if r["covered"]:
            common=set.intersection(*(groups[c] for c in feet))
            r["same_group"]=bool(common)
            r["level_rhyme"]=any(i<30 for i in common)
            r["level_unique"]=r["level_rhyme"] and not r["repeat_rhyme"]
    if r["eight"]:
        matches=[]
        for i in (2,4):
            a,b=tags(parts[i]),tags(parts[i+1])
            if len(a)==len(b)==k:
                matches.extend(x==y and x!="x" for x,y in zip(a,b))
        if matches:
            r["pos"]=mean(matches)
    body=clean(text[k+1:])
    grams=[body[i:i+2] for i in range(len(body)-1)]
    if body:
        r["repeat_char"]=1-len(set(body))/len(body)
    if grams:
        r["repeat_bigram"]=1-len(set(grams))/len(grams)
    r["match"]=longest(body)
    r["match_len"]=len(r["match"])
    r["motifs"]=motifs(text)
    scores=[]
    for a,b in combinations(r["motifs"],2):
        count=pairs[a,b]
        scores.append(math.log(count*len(train)/(freq[a]*freq[b]))/math.log(len(train)/count) if count else -1)
    if scores:
        r["npmi"]=mean(scores)
    return r

summary={}
for source in ("generated","reference"):
    results=[]
    with (out/(source+".jsonl")).open("w") as f:
        for row in rows:
            r=score(row[source],row["width"],source=="reference" or row["eos"])
            results.append(r)
            print(json.dumps({**row,**r},ensure_ascii=False),file=f)
    for width in (0,5,7):
        subset=[r for r in results if not width or r["width"]==width]
        report={}
        for key in ("eos","hold","four","eight","covered","same_group","level_rhyme",
                    "repeat_rhyme","level_unique","repeat_char","repeat_bigram","pos","npmi","match_len"):
            values=[r[key] for r in subset if key in r]
            if values:
                report[key]=dict(mean=mean(values),n=len(values),total=sum(values))
        lengths=[r["match_len"] for r in subset]
        report["match_max"]=max(lengths)
        report["match_median"]=float(np.median(lengths))
        summary[f"{source}_{width or 'all'}"]=report
for key,report in summary.items():
    print(key)
    for metric,value in report.items():
        if isinstance(value,dict):
            print(f"  {metric:16} {value['mean']:.4f}  n={value['n']}")
        else:
            print(f"  {metric:16} {value}")
save("summary.json",summary)
print("seconds",round(time.monotonic()-start,1),out)
