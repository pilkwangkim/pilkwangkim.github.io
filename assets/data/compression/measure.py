"""Offline, CPU-only measurement of token probabilities and lossless coding.

Run: python measure.py > trace.json
The exact-integer interval grows with the message, so use short examples.
"""
import json
import math
import platform
import struct
import zlib

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
START = 248044  # <|endoftext|> used here as a fixed, unscored initial context
COPIES = 3
M = 1 << 24
TEXT = {
    "en": "Train K742 will leave from platform 8. Passengers for K742, please go to platform 8.\n",
    "ko": "K742 열차는 8번 승강장에서 출발합니다. K742 열차 이용객은 8번 승강장으로 와 주세요.\n",
}


def predictions(model):
    """Each call to this generator starts a fresh causal state."""
    cache, prev = None, START
    while True:
        output = model(input_ids=torch.tensor([[prev]]), use_cache=True, past_key_values=cache)
        cache = output.past_key_values
        # Normalize the bfloat16 logits in float64.
        logq = output.logits[0, -1].double().log_softmax(dim=0).numpy()
        # One count per token, then divide the remaining counts by cumulative mass.
        vocab = len(logq)
        assert vocab < M
        cdf = np.arange(vocab + 1, dtype=np.int64)
        cdf[1:] += np.floor((M - vocab) * np.cumsum(np.exp(logq))).astype(np.int64)
        cdf[-1] = M
        assert np.all(cdf[1:] > cdf[:-1])
        prev = yield logq, cdf


def dyadic_cell(low, high, denom):
    """Find the shortest binary prefix whose whole cell fits in [low, high)/denom."""
    # Smallest n for which 1/2**n <= (high-low)/denom.
    n = ((denom - 1) // (high - low)).bit_length()
    while True:
        k = ((low << n) + denom - 1) // denom
        if (k + 1) * denom <= (high << n):
            return n, k
        n += 1


def encode(model, ids, probe=None):
    """Track [low, high)/denom exactly by multiplying the denominator at each step."""
    low, high, denom = 0, 1, 1
    raw, quantized = [], []
    stream = predictions(model)
    prev = None
    for position, symbol in enumerate(ids):
        logq, cdf = stream.send(prev)
        if probe is not None and position % (len(ids) // COPIES) == probe["index"]:
            # Read the probability of '9' before supplying the observed '8'.
            logp = logq[probe["alternate_id"]]
            probe["alt_bits"].append(-float(logp) / math.log(2))
        a, b = int(cdf[symbol]), int(cdf[symbol + 1])
        raw.append(-float(logq[symbol]) / math.log(2))
        quantized.append(math.log2(M / (b - a)))
        width = high - low
        low, high = M * low + width * a, M * low + width * b
        denom *= M
        prev = symbol
    n, k = dyadic_cell(low, high, denom)
    assert 0 <= n - math.fsum(quantized) < 2
    payload = (k << (-n % 8)).to_bytes((n + 7) // 8, 'big')
    packet = struct.pack('>HH', len(ids), n) + payload
    return raw, quantized, packet


def decode(model, packet):
    """Recreate each CDF from decoded IDs alone. No original text or encoder cache."""
    count, n = struct.unpack('>HH', packet[:4])
    if len(packet) != 4 + (n + 7) // 8:
        raise ValueError('Unexpected packet length')
    # Use the left endpoint k/2**n. It lies in the message interval.
    num = int.from_bytes(packet[4:], 'big') >> (-n % 8)
    den = 1 << n
    stream = predictions(model)
    prev = None
    result = []
    for _ in range(count):
        _, cdf = stream.send(prev)
        scaled = num * M
        symbol = int(np.searchsorted(cdf, scaled // den, side='right')) - 1
        a, b = int(cdf[symbol]), int(cdf[symbol + 1])
        num, den = scaled - a * den, (b - a) * den
        assert 0 <= num < den
        result.append(symbol)
        prev = symbol
    return result


def stats(values, byte_count):
    bits = math.fsum(values)
    bpt = bits / len(values)
    return dict(bits=bits, bpt=bpt, bpb=bits / byte_count, ppl=2**bpt)


def measure(text, tokenizer, model):
    unit = tokenizer.encode(text, add_special_tokens=False)
    ids = unit * COPIES
    message = text * COPIES
    assert tokenizer.encode(message, add_special_tokens=False) == ids
    pieces = []
    for i in unit:
        part = tokenizer.decode([i], clean_up_tokenization_spaces=False)
        pieces.append(dict(id=i, text=part, bytes=len(part.encode())))
    # Both samples happen to have individually valid UTF-8 pieces.
    assert ''.join(p['text'] for p in pieces) == text
    n, size = len(unit), len(text.encode())
    index = next(i for i, p in enumerate(pieces) if p['text'] == '8')
    alternate, = tokenizer.encode('9', add_special_tokens=False)
    # Changing that digit alone preserves all token boundaries in these two examples.
    edited = tokenizer.encode(text.replace('8', '9', 1), add_special_tokens=False)
    assert edited == unit[:index] + [alternate] + unit[index+1:]
    probe = dict(index=index, alternate_id=alternate, alt_bits=[])
    raw, quantized, packet = encode(model, ids, probe)
    assert len(probe['alt_bits']) == COPIES
    recovered = decode(model, packet)
    assert recovered == ids
    restored = tokenizer.decode(recovered, clean_up_tokenization_spaces=False)
    assert restored.encode() == message.encode()
    passes = []
    for j in range(COPIES):
        values = raw[j*n:(j+1)*n]
        passes.append(dict(**stats(values, size), surprisal=values,
                           quantized=quantized[j*n:(j+1)*n]))
    # A fresh causal state and identical inputs always reproduce the first pass.
    count, bits = struct.unpack('>HH', packet[:4])
    codec = dict(count=count, quantized_bits=math.fsum(quantized), payload_bits=bits,
                 padding_bits=(-bits) % 8, header_bytes=4, packet_bytes=len(packet),
                 packet_hex=packet.hex(), verified=True)
    return dict(text=text, bytes=size, tokens=n, pieces=pieces, passes=passes,
                total=stats(raw, size * COPIES), reset=stats(raw[:n] * COPIES, size * COPIES),
                platform=probe, codec=codec, zlib_bytes=len(zlib.compress(message.encode(), level=9)))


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
                  torch=str(torch.__version__), numpy=np.__version__, transformers=transformers.__version__,
                  zlib=zlib.ZLIB_RUNTIME_VERSION, device='cpu', threads=torch.get_num_threads(),
                  model_class=type(model).__name__, dtype=str(model.dtype).removeprefix('torch.'), attention='eager',
                  vocabulary=model.config.vocab_size, cdf_total=M, copies=COPIES)
    samples = {lang: measure(text, tokenizer, model) for lang, text in TEXT.items()}
    trace = dict(model=MODEL, revision=REVISION, start_id=START, config=config, samples=samples)
    print(json.dumps(trace, ensure_ascii=False, allow_nan=False, separators=(',', ':')))


if __name__ == '__main__':
    main()
