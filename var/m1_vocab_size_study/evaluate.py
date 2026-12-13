import argparse
import csv
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

from tokenizer_lab_code.storage import file_sha256, load_model, write_json


FULL = Path("var/m1_optional/tinystories_10k_full")
CACHE = FULL / "counts.json"
LARGE = FULL / "tokenizer.json"
VALID = Path("var/tinystories_raw/TinyStoriesV2-GPT4-valid.txt")
MARKER = "<|endoftext|>"
SAMPLE_SIZE = 1000


def verify_models(small_path):
    cache = json.loads(CACHE.read_text(encoding="utf-8"))
    models = []
    for path, size in ((small_path, 4096), (LARGE, 10000)):
        saved = json.loads(path.read_text(encoding="utf-8"))
        metadata = saved["metadata"]
        if (
            Path(metadata["input"]).resolve() != CACHE.resolve()
            or metadata["variant"] != "incremental"
            or saved["special_tokens"] != cache["special_tokens"]
            or saved["pattern"] != cache["pattern"]
        ):
            raise ValueError(f"训练缓存或预分词设置不一致：{path}")
        model = load_model(path)
        if len(model.vocab) != size or len(model.merges) != size - 257:
            raise ValueError(f"词表或合并规则数不符：{path}")
        models.append(model)

    small, large = models
    if small.merges != large.merges[:len(small.merges)]:
        raise ValueError("4096 合并序列不是 10K 的前缀，请先检查两次训练来源")
    return small, large, cache


def plot(summary, path):
    values = [summary["bytes_per_token"][str(size)] for size in (4096, 10000)]
    upper = max(values)
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="720" height="240" viewBox="0 0 720 240">',
        '<rect width="720" height="240" fill="white"/>',
        '<g font-family="sans-serif" fill="#172033" font-size="16">',
        '<text x="28" y="38" font-size="23">TinyStories validation | UTF-8 bytes per token</text>',
        '<line x1="120" y1="58" x2="120" y2="184" stroke="#64748b"/>',
    ]
    for label, value, y, color in zip(
        ("4096", "10K"), values, (72, 131), ("#3464a4", "#087d68")
    ):
        width = 480 * value / upper
        parts.extend([
            f'<text x="32" y="{y + 25}">{label}</text>',
            f'<rect x="120" y="{y}" width="{width:.2f}" height="38" fill="{color}"/>',
            f'<text x="{130 + width:.2f}" y="{y + 25}">{value:.3f}</text>',
        ])
    savings = summary["relative_token_savings_10000"]
    parts.extend([
        f'<text x="28" y="218">Same {summary["sample_size"]:,} stories | 10K token savings: {savings:.2%}</text>',
        "</g></svg>",
    ])
    path.write_text("\n".join(parts), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--small", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    small, large, cache = verify_models(args.small)

    raw_validation = VALID.read_bytes()
    segments = raw_validation.decode("utf-8").split(MARKER)
    # 末段没有结束标记，排除。其余只去掉文档边界的空白。
    stories = [(i, text.strip()) for i, text in enumerate(segments[:-1], start=1) if text.strip()]
    if len(stories) < SAMPLE_SIZE:
        raise ValueError(f"完整非空故事只有 {len(stories)} 篇")
    # 把完整故事按原顺序分成等宽区间，每个区间取中间位置。
    sample = [stories[(2 * i + 1) * len(stories) // (2 * SAMPLE_SIZE)] for i in range(SAMPLE_SIZE)]
    rows = []
    for index, text in sample:
        raw = text.encode("utf-8")
        counts = []
        for model in (small, large):
            ids = model.encode(text)
            if model.decode(ids) != text:
                raise ValueError(f"故事 {index} 编解码不一致")
            counts.append(len(ids))
        tokens_4096, tokens_10000 = counts
        rows.append({
            "segment_index": index,
            "story_sha256": hashlib.sha256(raw).hexdigest(),
            "utf8_bytes": len(raw),
            "tokens_4096": tokens_4096,
            "tokens_10000": tokens_10000,
            "tokens_saved_10000": tokens_4096 - tokens_10000,
        })

    total_bytes = sum(row["utf8_bytes"] for row in rows)
    totals = {str(size): sum(row[f"tokens_{size}"] for row in rows) for size in (4096, 10000)}
    deltas = Counter()
    for row in rows:
        saved = row["tokens_saved_10000"]
        if saved > 0:
            deltas["fewer"] += 1
        elif saved < 0:
            deltas["more"] += 1
        else:
            deltas["equal"] += 1
    summary = {
        "sample_size": len(rows),
        "complete_nonempty_stories": len(stories),
        "selection": f"midpoints of {SAMPLE_SIZE} equal intervals in original order, nonempty marker-terminated stories only",
        "text_policy": "exclude <|endoftext|>, strip outer whitespace, keep internal text intact",
        "roundtrip_checks": len(rows) * 2,
        "training_source": cache["source"],
        "training_source_sha256_recorded_in_cache": cache["source_sha256"],
        "cache": {"path": str(CACHE), "sha256": file_sha256(CACHE)},
        "validation": {"path": str(VALID), "sha256": hashlib.sha256(raw_validation).hexdigest()},
        "models": {
            str(size): {"path": str(path), "sha256": file_sha256(path)}
            for size, path in ((4096, args.small), (10000, LARGE))
        },
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "implementation_sha256": {
            path: file_sha256(path)
            for path in ("tokenizer_lab_code/incremental.py", "tokenizer_lab_code/tokenizer.py", __file__)
        },
        "utf8_bytes": total_bytes,
        "tokens": totals,
        "bytes_per_token": {size: total_bytes / count for size, count in totals.items()},
        "relative_token_savings_10000": (totals["4096"] - totals["10000"]) / totals["4096"],
        "stories_10000_fewer_equal_more": {label: deltas[label] for label in ("fewer", "equal", "more")},
    }
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "per_story.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(summary, args.out / "bytes_per_token.svg")
    write_json(args.out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
