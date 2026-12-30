"""A six-prefix, single-token diagnostic. Run offline: python order.py > order.json

The two-clause pairs vary the order of the same two sentences. The last pair
uses different wording and serves only as a separate illustration. These
six prompts cannot establish general performance or a model mechanism.
"""
import json
import math
import platform
import sys

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = 'Qwen/Qwen3.5-0.8B'
REVISION = '2fc06364715b967f1860aea9cf38778875588b17'
START = 248044
CUE = '\nK742 열차의 현재 출발 승강장은 '  # Includes the final ASCII space.


def cases():
    for old, new in [('8', '9'), ('9', '8')]:
        before = f'변경 전 K742 열차의 출발 승강장은 {old}번이었습니다.'
        now = f'현재 K742 열차의 출발 승강장은 {new}번입니다.'
        yield 'old_then_current', old, new, before + ' ' + now + CUE
        yield 'current_then_old', old, new, now + ' ' + before + CUE
    for old, new in [('8', '9'), ('9', '8')]:
        change = f'K742 열차의 출발 승강장이 {old}번에서 {new}번으로 변경되었습니다.'
        yield 'from_to', old, new, change + CUE


def evaluate(model, tokenizer, order, old, new, prefix):
    def ids(text):
        return tokenizer.encode(text, add_special_tokens=False)

    context = ids(prefix)
    assert tokenizer.decode(context, clean_up_tokenization_spaces=False) == prefix
    digits = {}
    for digit in ('8', '9'):
        token, = ids(digit)
        assert ids(prefix + digit) == context + [token]
        assert ids(prefix + digit + '번입니다.')[:len(context)+1] == context + [token]
        digits[digit] = token

    # Reset the cache for each prefix. Take the same one-token steps as measure.py.
    cache = None
    for token in [START, *context]:
        out = model(input_ids=torch.tensor([[token]]), use_cache=True, past_key_values=cache)
        cache = out.past_key_values
    logq = out.logits[0, -1].double().log_softmax(dim=0)
    probabilities = {d: math.exp(float(logq[t])) for d, t in digits.items()}
    bits = {d: -float(logq[t]) / math.log(2) for d, t in digits.items()}
    # Positive when the correct (current) platform costs fewer bits.
    margin = bits[old] - bits[new]
    return dict(order=order, old=old, current=new, prefix=prefix, prefix_tokens=len(context),
                digit_ids=digits, probabilities=probabilities, bits=bits,
                old_minus_current_bits=margin)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    local = dict(revision=REVISION, local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **local)
    assert tokenizer.convert_tokens_to_ids('<|endoftext|>') == START
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, attn_implementation='eager', **local
    ).to('cpu').eval()
    assert model.dtype == torch.bfloat16, model.dtype
    config = dict(python=platform.python_version(), platform=platform.platform(),
                  torch=str(torch.__version__), transformers=transformers.__version__,
                  device='cpu', threads=torch.get_num_threads(), model_class=type(model).__name__,
                  dtype=str(model.dtype).removeprefix('torch.'), attention='eager', vocabulary=model.config.vocab_size,
                  normalization='float64 log-softmax over the full vocabulary',
                  chat_template=False)
    rows = []
    for inputs in cases():
        row = evaluate(model, tokenizer, *inputs)
        print(row['order'], row['current'], row['probabilities'],
              row['old_minus_current_bits'], file=sys.stderr, flush=True)
        rows.append(row)
    result = dict(model=MODEL, revision=REVISION, start_id=START, config=config, cases=rows)
    print(json.dumps(result, allow_nan=False, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
