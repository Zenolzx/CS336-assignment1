"""A 版：全量重统计。只填写 A1-A4，主循环由教师提供。"""
from .common import adjacent_pairs

from collections import Counter

from .common import MergeStep, Pair, Sequence, TrainingResult, Word, check_record, initialize


def count_pairs(words: list[Word]) -> Counter[Pair]:
    """TODO A1：返回所有 pre-token 的加权相邻 pair 频次。

    可调用 common.adjacent_pairs。每个位置贡献 word.frequency。
    例如 Word((b'a', b'a', b'a'), 3) 对 (b'a', b'a') 贡献 6。
    不计跨 Word 的 pair；不能修改输入。空输入返回空 Counter。
    """
    pair_counts = Counter()

    for word in words:
        word_pair_counts = adjacent_pairs(word.tokens)

        for pair, count in word_pair_counts.items():
            pair_counts[pair] += count * word.frequency

    return pair_counts


def select_pair(pair_counts: Counter[Pair]) -> Pair | None:
    """TODO A2：选择频次最大且为正的 pair；没有候选时返回 None。

    平局按 pair 的 bytes 元组字典序取较大者，而不是按拼接后的 bytes。
    比较规则与插入顺序无关，不能修改输入。
    """
    best_pair = None
    best_count = 0

    for pair, count in pair_counts.items():
        if count <= 0:
            continue

        if count > best_count:
            best_pair = pair
            best_count = count
        elif count == best_count and pair > best_pair:
            best_pair = pair

    return best_pair
        


def merge_sequence(sequence: Sequence, pair: Pair) -> Sequence:
    """TODO A3：从左向右合并所有不重叠的指定 pair，返回新 tuple。

    (a,a,a) 合并 (a,a) 得 (aa,a)，不是 (a,aa)，也不是 (aaa,)。
    未命中、空序列和单 token 序列保持不变。不能跨 pre-token 合并。
    """
    result = []
    i = 0

    while i < len(sequence):
        if (
            i + 1 < len(sequence)
            and (sequence[i], sequence[i + 1]) == pair
        ):
            result.append(sequence[i] + sequence[i + 1])
            i += 2
        else:
            result.append(sequence[i])
            i += 1

    return tuple(result)


def record_merge(result: TrainingResult, pair: Pair) -> None:
    """TODO A4：原地追加 merges，并登记 pair 拼接后的 bytes。

    用教师提供的 result.register_token(raw) 登记合并后的 bytes：它负责分配
    连续 ID、复用已有词条和同步反向索引。merges 仍须记录本次 pair。
    不要改变已有 ID、trace 或普通字节的映射。
    """
    result.merges.append(pair)
    result.register_token(pair[0] + pair[1])


def train(
    counts: Counter[bytes],
    vocab_size: int,
    special_tokens: list[str] | None = None,
    *,
    trace: bool = False,
) -> TrainingResult:
    """教师提供：停止条件、训练调度与观察记录。"""
    words, result = initialize(counts, vocab_size, special_tokens)
    while len(result.vocab) < vocab_size:
        pair_counts = count_pairs(words)
        pair = select_pair(pair_counts)
        if pair is None:
            break
        old_length = sum(len(word.tokens) for word in words)
        for word in words:
            word.tokens = merge_sequence(word.tokens, pair)
        if sum(len(word.tokens) for word in words) >= old_length:
            raise AssertionError("A2/A3 没有产生有效合并，请检查候选和序列更新")
        previous = len(result.merges)
        record_merge(result, pair)
        check_record(result, pair, previous)
        if trace:
            result.trace.append(MergeStep(previous, pair, pair_counts[pair]))
    return result
