"""Run from the WSL repository root with .venv/bin/python var/poetry/tangsong20.py."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import sys
import tempfile
from zipfile import ZipFile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lab_tools.train import run
from tokenizer_lab_code.storage import file_sha256, write_json
from training_lab_code.checkpoint import read_checkpoint
from training_lab_code.data import Dataset
from transformer_lab_code.model import TransformerLM
from generation_lab_code.sampling import generate

root = Path("var/poetry/tangsong20")
archive = Path("var/poetry/tang-five.B6OFLI/corpus/chinese-poetry.zip")
data = root / "data"
config = root / "config.json"
settings = dict(
    model=dict(vocab_size=8192, context_length=128, d_model=384, num_layers=8,
               num_heads=8, d_ff=1024, rope_theta=10000, use_rope=True,
               use_norm=True, ffn_type="swiglu", tie_embeddings=False),
    training=dict(batch_size=16, gradient_accumulation=4, total_steps=10000,
                  schedule_steps=10000, warmup_steps=400, max_lr=0.0005,
                  min_lr=0.00005, beta1=0.9, beta2=0.95, eps=1e-8,
                  weight_decay=0.01, max_grad_norm=1.0, precision="bf16",
                  eval_every=250, eval_batches=32, eval_batch_size=16,
                  eval_context_length=128, save_every=250, seed=42)
)

def prepare():
    if (data / "manifest.json").exists():
        Dataset(data)
        print((data / "manifest.json").read_text())
        return
    data.mkdir(parents=True, exist_ok=True)
    poems = {}
    counts = Counter()
    with ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            match = re.fullmatch(r"[^/]+/\u5168\u5510\u8bd7/poet\.(tang|song)\.\d+\.json", name)
            if not match:
                continue
            for item in json.loads(z.read(name)):
                text = "".join("".join(item["paragraphs"]).split())
                key = re.sub(r"[\u3002\uff0c\uff01\uff1f\uff1b]", "", text)
                if key and key not in poems:
                    poems[key] = text
                    counts[match[1]] += 1
    assert counts["tang"] and counts["song"]
    docs = list(poems.values())
    random.Random(42).shuffle(docs)
    n = len(docs)
    splits = dict(train=docs[:n*98//100], valid=docs[n*98//100:n*99//100],
                  test=docs[n*99//100:])
    freq = Counter("".join(splits["train"]))
    vocab = ["<EOS>", "<UNK>"] + [c for c, _ in freq.most_common(8190)]
    assert len(vocab) == 8192
    ids = {char: i for i, char in enumerate(vocab)}
    write_json(data / "tokenizer.json", dict(format="char-v1", vocab=vocab))
    manifest = dict(format="cs336-course-data-v1", vocab_size=len(vocab), eos_id=0,
                    tokenizer_sha256=file_sha256(data / "tokenizer.json"),
                    archive_sha256=file_sha256(archive), counts=dict(counts))
    for split, texts in splits.items():
        source = data / f"{split}.txt"
        source.write_text("\n".join(texts) + "\n", encoding="utf-8")
        tokens = np.fromiter((ids.get(c, 1) if c else 0 for text in texts
                              for c in (*text, "")), dtype=np.uint16)
        path = data / f"{split}.npy"
        np.save(path, tokens)
        manifest[split] = dict(poems=len(texts), tokens=len(tokens), dtype="uint16",
                               unknown=int((tokens == 1).sum()), sha256=file_sha256(path),
                               source_sha256=file_sha256(source))
    write_json(config, settings)
    write_json(data / "manifest.json", manifest)
    Dataset(data)
    print(json.dumps(manifest, indent=2))

def sample(folder, prompt):
    dataset = Dataset(data)
    saved = read_checkpoint(folder / "last.pt")
    assert saved["extra"]["data_identity"] == dataset.identity
    vocab = json.loads(dataset.tokenizer_path.read_text())["vocab"]
    mapping = {c:i for i,c in enumerate(vocab)}
    if not prompt or any(c not in mapping for c in prompt):
        raise ValueError("Use a nonempty prompt with characters in the training vocabulary")
    model = TransformerLM(**saved["extra"]["config"]["model"], device="cuda")
    model.load_state_dict(saved["model"])
    prefix = torch.tensor([[mapping[c] for c in prompt]], device="cuda")
    for seed in range(3):
        tokens = generate(model, prefix, 96, 0.8, 0.9, 0, seed)[0].tolist()
        print("".join(vocab[i] for i in tokens))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "bench", "train", "resume", "sample"])
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--prompt", default="\u660e\u6708\u7167\u5b64\u821f\uff0c")
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare()
    elif args.mode == "sample":
        sample(args.folder or root / "main", args.prompt)
    else:
        assert torch.cuda.is_bf16_supported()
        folder = args.folder or root / "main"
        stop = None
        resume = None
        if args.mode == "bench":
            folder = Path(tempfile.mkdtemp(prefix="bench-", dir=root))
            stop = 60
        if args.mode == "resume":
            resume = folder / "last.pt"
        print(folder, flush=True)
        summary = run(config, data, folder, device="cuda", resume=resume, stop_after=stop)
        print(json.dumps(summary, indent=2))
