import argparse
import csv
import itertools
import json
import math
import os
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import torch

from lab_tools.prepare import prepare as encode_data
from lab_tools.submission import validate_run
from lab_tools.train import source_digest
from tokenizer_lab_code.storage import file_sha256, load_model, write_json
from training_lab_code.checkpoint import read_checkpoint
from training_lab_code.data import Dataset
from transformer_lab_code.model import TransformerLM


ROOT = Path("var/m5_clue_checkpoints")
OLD = Path("var/m5_clue_retake")
EVIDENCE = Path("var/experiment_notes/m5-clue-checkpoints")
FOODS = ("soup", "chicken", "cookie", "juice", "pear", "pizza", "egg", "candy")
COLORS = ("red", "blue")
ITEMS = ("key", "coin")
STEPS = (100, 300, 1000)
RUNS = [(seed, heads, f"seed{seed}_heads{heads}") for seed in (123, 456) for heads in (8, 16)]
DATA_SEED = 20261212


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_examples(foods, tokenizer, context):
    for task, idx, nuisance, order_items, order_foods in itertools.product(
        ("single", "double"), range(2), range(2), range(2), range(2)
    ):
        food_pair = "|".join(foods)
        pair_id = f"{food_pair}:{task}:{idx}:{nuisance}:{order_items}:{order_foods}"
        for flip in range(2):
            key_color = nuisance if task == "single" else flip
            food_order = flip if task == "single" else nuisance
            item_facts = [f"The {item} is in the {COLORS[key_color ^ i]} box." for i, item in enumerate(ITEMS)]
            food_facts = [f"The {color} box contains {foods[food_order ^ i]}." for i, color in enumerate(COLORS)]
            query = (
                f"The {COLORS[idx]} box contains" if task == "single"
                else f"The box with the {ITEMS[idx]} contains"
            )
            answer_color = idx if task == "single" else key_color ^ idx
            answer = foods[food_order ^ answer_color]
            other = foods[food_order ^ answer_color ^ 1]
            prompt = " ".join([*item_facts[::1-2*order_items], *food_facts[::1-2*order_foods], query])
            ids = tokenizer.encode(prompt)
            answer_ids = tokenizer.encode(" " + answer)
            other_ids = tokenizer.encode(" " + other)
            if (len(answer_ids) != 1 or len(other_ids) != 1 or answer_ids == other_ids
                or len(ids) >= context
                or tokenizer.encode(prompt + " " + answer) != ids + answer_ids
                or tokenizer.encode(prompt + " " + other) != ids + other_ids):
                raise ValueError(f"候选 token 或上下文检查失败：{pair_id}")
            yield dict(food_pair=food_pair, pair_id=pair_id, task=task, flip=flip, prompt=prompt,
                       prompt_ids=ids, answer=answer, other=other,
                       answer_id=answer_ids[0], other_id=other_ids[0])


def setup():
    if (ROOT / "frozen.json").exists():
        verify_frozen(include_test=True)
        print(f"复用已冻结的数据和配置：{ROOT}")
        return
    baseline = read(OLD / "configs/heads8.json")
    tokenizer_path = OLD / "data/tokenizer.json"
    tokenizer = load_model(tokenizer_path)
    old_words = {word for part in read(OLD / "split_pairs.json").values() for pair in part for word in pair}
    assert old_words.isdisjoint(FOODS)
    splits = {part: [] for part in ("train", "valid", "test")}
    for i, j in itertools.combinations(range(len(FOODS)), 2):
        distance = min(j - i, len(FOODS) - (j - i))
        part = {1: "train", 2: "train", 3: "test", 4: "valid"}[distance]
        splits[part].append((FOODS[i], FOODS[j]))
    assert [len(splits[part]) for part in splits] == [16, 4, 8]
    assert all({food for pair in pairs for food in pair} == set(FOODS) for pairs in splits.values())

    (ROOT / "configs").mkdir(parents=True, exist_ok=True)
    written = [ROOT / "split_pairs.json"]
    write_json(written[0], splits)
    rng = random.Random(DATA_SEED)
    all_prompts = set()
    for part, pairs in splits.items():
        rows = [row for pair in pairs for row in make_examples(pair, tokenizer, baseline["model"]["context_length"])]
        prompts = {tuple(row["prompt_ids"]) for row in rows}
        assert len(prompts) == len(rows) == len(pairs) * 64 and all_prompts.isdisjoint(prompts)
        all_prompts.update(prompts)
        variants = defaultdict(list)
        for row in rows:
            variants[row["pair_id"]].append(row)
        assert all(len(v) == 2 and v[0]["answer_id"] == v[1]["other_id"]
                   and v[1]["answer_id"] == v[0]["other_id"] and {r["flip"] for r in v} == {0, 1}
                   for v in variants.values())
        rng.shuffle(rows)
        jsonl = ROOT / f"{part}.jsonl"
        jsonl.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        written.append(jsonl)
        if part != "test":
            document = ROOT / f"{part}.txt"
            document.write_text("".join(f"{row['prompt']} {row['answer']}.<|endoftext|>\n" for row in rows),
                                encoding="utf-8")
            written.append(document)
        print(f"{part}: {len(pairs)} food pairs, {len(rows)} questions")

    for seed, heads, key in RUNS:
        config = read(OLD / "configs/heads8.json")
        config["model"]["num_heads"] = heads
        config["training"]["seed"] = seed
        cfg = ROOT / "configs" / f"{key}.json"
        write_json(cfg, config)
        written.append(cfg)
    manifest = encode_data(tokenizer_path, ROOT / "train.txt", ROOT / "valid.txt", ROOT / "data")
    written.extend(ROOT / "data" / name for name in ("manifest.json", "train.npy", "valid.npy", "tokenizer.json"))
    write_json(ROOT / "frozen.json", dict(
        files={str(p): file_sha256(p) for p in written},
        data_seed=DATA_SEED, code_sha256=source_digest(),
        protocol_sha256=file_sha256(__file__),
        steps=list(STEPS),
        selection=["validation single paired correct count descending",
                   "validation single question correct count descending", "step ascending"],
        test_single_gate=dict(question_accuracy_min=0.75, paired_accuracy_min=0.50),
    ))
    print(f"冻结完成，train/valid token 数：{manifest['train']['tokens']}/{manifest['valid']['tokens']}")


def verify_frozen(include_test=False):
    frozen = read(ROOT / "frozen.json")
    if frozen["code_sha256"] != source_digest() or frozen["protocol_sha256"] != file_sha256(__file__):
        raise ValueError("课程源码或实验脚本与冻结时不同")
    for path, digest in frozen["files"].items():
        if include_test or Path(path).name != "test.jsonl":
            if file_sha256(path) != digest:
                raise ValueError(f"文件与冻结时不同：{path}")
    return frozen


def snapshot(out, step):
    return out / f"step-{step}.pt"


def train_one(key):
    frozen = verify_frozen()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用")
    config = ROOT / "configs" / f"{key}.json"
    out = ROOT / "runs" / key
    (ROOT / "logs").mkdir(exist_ok=True)
    last = out / "last.pt"
    for step in STEPS:
        saved = snapshot(out, step)
        if saved.exists():
            if read_checkpoint(saved)["iteration"] != step:
                raise ValueError(f"快照步数不符：{saved}")
            continue

        current = 0
        if last.exists():
            payload = read_checkpoint(last)
            current = payload["iteration"]
            if (payload["extra"]["config"] != read(config)
                or payload["extra"]["code_sha256"] != frozen["code_sha256"]
                or payload["extra"]["data_identity"] != frozen["files"][str(ROOT / "data/manifest.json")]):
                raise ValueError(f"无法恢复，配置、代码或数据与冻结时不同：{last}")
            del payload
        if current > step:
            raise ValueError(f"已到 {current} 步却缺少第 {step} 步快照：{out}")
        summary_path = out / "summary.json"
        if current != step or not summary_path.exists() or read(summary_path)["step"] != step:
            command = [sys.executable, "-m", "lab_tools.train", "--config", str(config),
                       "--data", str(ROOT / "data"), "--out", str(out), "--device", "cuda",
                       "--stop-after", str(step)]
            if current:
                command.extend(["--resume", str(last)])
            log = ROOT / "logs" / f"{key}.log"
            with log.open("a", encoding="utf-8") as stream:
                stream.write(f"\n{key}: {current} -> {step}\n")
                stream.flush()
                with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True) as process:
                    for line in process.stdout:
                        print(line, end="", flush=True)
                        stream.write(line)
                        stream.flush()
                    if process.wait() != 0:
                        raise subprocess.CalledProcessError(process.returncode, command)
        if read_checkpoint(last)["iteration"] != step:
            raise ValueError(f"训练未到预定步数：{last}")
        os.link(last, saved)
        print(f"已保留 {saved}", flush=True)
    validate_run(out)


def load_runs(frozen):
    data = Dataset(ROOT / "data")
    result = {}
    for seed, heads, key in RUNS:
        out = ROOT / "runs" / key
        summary, config, provenance = validate_run(out)
        assert config == read(ROOT / "configs" / f"{key}.json")
        assert (provenance["data_identity"] == data.identity
                and provenance["tokenizer_sha256"] == data.manifest["tokenizer_sha256"]
                and provenance["code_sha256"] == frozen["code_sha256"]
                and provenance["device"] == "cuda"
                and summary["step"] == 1000 and summary["tokens"] == 4096000)
        result[key] = (seed, heads, out, config, provenance)
    assert len({entry[4]["parameters"] for entry in result.values()}) == 1
    return result


@torch.inference_mode()
def score(rows, out, config, provenance, step):
    path = snapshot(out, step)
    payload = read_checkpoint(path)
    extra = payload["extra"]
    assert (payload["iteration"] == step and extra["config"] == config
            and extra["code_sha256"] == provenance["code_sha256"]
            and extra["data_identity"] == provenance["data_identity"])
    model = TransformerLM(**config["model"], device="cuda")
    model.load_state_dict(payload["model"])
    model.eval()
    del payload

    by_length = defaultdict(list)
    for row in rows:
        by_length[len(row["prompt_ids"])].append(row)
    result = []
    for group in by_length.values():
        for offset in range(0, len(group), 32):
            batch = group[offset:offset + 32]
            x = torch.tensor([r["prompt_ids"] for r in batch], device="cuda")
            candidates = torch.tensor([[r["answer_id"], r["other_id"]] for r in batch], device="cuda")
            logits = model(x)[:, -1, :].gather(1, candidates).cpu().tolist()
            for row, (a, b) in zip(batch, logits, strict=True):
                if not math.isfinite(a - b):
                    raise ValueError(f"非有限模型分数：{row['pair_id']}")
                result.append(dict(food_pair=row["food_pair"], pair_id=row["pair_id"], task=row["task"],
                                   flip=row["flip"], answer=row["answer"], other=row["other"],
                                   answer_logit=a, other_logit=b, margin=a-b, correct=int(a > b)))
    return result


def summarize(rows, metadata, by_food=False):
    grouped = defaultdict(list)
    for row in rows:
        group = (row["task"], row["food_pair"]) if by_food else (row["task"], "")
        grouped[group].append(row)
    totals = []
    for (task, food_pair), group in sorted(grouped.items()):
        pairs = defaultdict(list)
        for row in group:
            pairs[row["pair_id"]].append(row)
        assert all(len(items) == 2 and {item["flip"] for item in items} == {0, 1} for items in pairs.values())
        questions_correct = sum(row["correct"] for row in group)
        paired_correct = sum(all(row["correct"] for row in items) for items in pairs.values())
        totals.append(dict(**metadata, task=task, food_pair=food_pair,
                           questions_correct=questions_correct, questions=len(group),
                           question_accuracy=questions_correct/len(group),
                           paired_correct=paired_correct, pairs=len(pairs),
                           paired_accuracy=paired_correct/len(pairs)))
    return totals


def select():
    frozen = verify_frozen()
    runs = load_runs(frozen)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    selection_path = EVIDENCE / "selection.json"
    if selection_path.exists():
        print(f"验证选点已锁定：{selection_path}")
        return
    rows = read_rows(ROOT / "valid.jsonl")
    all_details, all_scores, selections = [], [], {}
    for key, (seed, heads, out, config, provenance) in runs.items():
        scores = []
        for step in STEPS:
            metadata = dict(run=key, seed=seed, heads=heads, step=step)
            result = score(rows, out, config, provenance, step)
            all_details.extend(dict(**metadata, **row) for row in result)
            scores.extend(summarize(result, metadata))
        single = [row for row in scores if row["task"] == "single"]
        best = max(single, key=lambda row: (row["paired_correct"], row["questions_correct"], -row["step"]))
        selections[key] = dict(step=best["step"], validation_single=best,
                               compared_snapshots={str(s): file_sha256(snapshot(out, s)) for s in STEPS})
        all_scores.extend(scores)
        print(f"{key} 选第 {best['step']} 步；验证单线索成对 {best['paired_correct']}/{best['pairs']}")
    write_csv(EVIDENCE / "validation_summary.csv", all_scores)
    write_csv(EVIDENCE / "validation_per_question.csv", all_details)
    write_json(selection_path, dict(frozen_sha256=file_sha256(ROOT / "frozen.json"),
                                    validation_summary_sha256=file_sha256(EVIDENCE / "validation_summary.csv"),
                                    runs=selections))


def test():
    frozen = verify_frozen(include_test=True)
    selection = read(EVIDENCE / "selection.json")
    assert selection["frozen_sha256"] == file_sha256(ROOT / "frozen.json")
    assert selection["validation_summary_sha256"] == file_sha256(EVIDENCE / "validation_summary.csv")
    runs = load_runs(frozen)
    if (EVIDENCE / "comparison.csv").exists():
        print(f"已完成测试：{EVIDENCE / 'comparison.csv'}")
        return

    rows = read_rows(ROOT / "test.jsonl")
    all_details, all_scores, by_food, comparisons = [], [], [], []
    gate = frozen["test_single_gate"]
    for key, (seed, heads, out, config, provenance) in runs.items():
        chosen = selection["runs"][key]
        for s in STEPS:
            assert file_sha256(snapshot(out, s)) == chosen["compared_snapshots"][str(s)]
        unique_steps = sorted({chosen["step"], 1000})
        results = {s: score(rows, out, config, provenance, s) for s in unique_steps}
        metrics = {}
        for step, result in results.items():
            metadata = dict(run=key, seed=seed, heads=heads, step=step, selected=int(step == chosen["step"]))
            all_details.extend(dict(**metadata, **row) for row in result)
            by_food.extend(summarize(result, metadata, by_food=True))
            totals = {row["task"]: row for row in summarize(result, metadata)}
            single = totals["single"]
            passed = (single["question_accuracy"] >= gate["question_accuracy_min"]
                      and single["paired_accuracy"] >= gate["paired_accuracy_min"])
            for task, row in totals.items():
                row["single_gate"] = "pass" if passed else "fail"
                row["double_status"] = ("eligible" if passed else "inconclusive") if task == "double" else ""
                all_scores.append(row)
            metrics[step] = totals
        for task in ("single", "double"):
            best, final = metrics[chosen["step"]][task], metrics[1000][task]
            status = ""
            if task == "double":
                status = ("eligible" if best["single_gate"] == final["single_gate"] == "pass" else "inconclusive")
            comparisons.append(dict(
                run=key, seed=seed, heads=heads, task=task, selected_step=chosen["step"],
                final_step=1000, same_checkpoint=int(chosen["step"] == 1000),
                questions=best["questions"], pairs=best["pairs"],
                selected_questions_correct=best["questions_correct"], final_questions_correct=final["questions_correct"],
                selected_paired_correct=best["paired_correct"], final_paired_correct=final["paired_correct"],
                question_delta_pp=round(100*(best["question_accuracy"]-final["question_accuracy"]), 6),
                paired_delta_pp=round(100*(best["paired_accuracy"]-final["paired_accuracy"]), 6),
                selected_single_gate=best["single_gate"], final_single_gate=final["single_gate"],
                double_comparison_status=status))
            print(f"{key} {task}: step {chosen['step']} vs 1000; "
                  f"questions {best['questions_correct']}/{best['questions']} vs {final['questions_correct']}/{final['questions']}; "
                  f"paired {best['paired_correct']}/{best['pairs']} vs {final['paired_correct']}/{final['pairs']}; "
                  f"single gates {best['single_gate']}/{final['single_gate']}")
    write_csv(EVIDENCE / "test_per_question.csv", all_details)
    write_csv(EVIDENCE / "test_summary.csv", all_scores)
    write_csv(EVIDENCE / "test_by_food_pair.csv", by_food)
    write_csv(EVIDENCE / "comparison.csv", comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "train", "select", "test"))
    parser.add_argument("--run", choices=[key for _, _, key in RUNS])
    args = parser.parse_args()
    if (args.action == "train") != bool(args.run):
        parser.error("train 必须指定 --run，其他动作不使用 --run")
    if args.action == "train":
        train_one(args.run)
    else:
        {"prepare": setup, "select": select, "test": test}[args.action]()
