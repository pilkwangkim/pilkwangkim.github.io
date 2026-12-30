"""Place next to measure.py, then run python -B change.py > change.json.

Encode two streams independently. Only the third announcement changes.
Each decoder uses the packet and the shared model with a fresh causal state.
"""
import json
import math
import platform
import struct

import torch
import measure as m


def roundtrip(model, tokenizer, message):
    ids = tokenizer.encode(message, add_special_tokens=False)
    raw, quantized, packet = m.encode(model, ids)
    recovered = m.decode(model, packet)
    restored = tokenizer.decode(recovered, clean_up_tokenization_spaces=False)
    assert recovered == ids and restored.encode() == message.encode()
    count, bits = struct.unpack('>HH', packet[:4])
    codec = dict(count=count, quantized_bits=math.fsum(quantized), payload_bits=bits,
                 padding_bits=(-bits) % 8, header_bytes=4, packet_bytes=len(packet),
                 packet_hex=packet.hex(), verified=True)
    return ids, raw, codec


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    local = dict(revision=m.REVISION, local_files_only=True, trust_remote_code=False)
    tokenizer = m.AutoTokenizer.from_pretrained(m.MODEL, **local)
    assert tokenizer.convert_tokens_to_ids('<|endoftext|>') == m.START
    model = m.AutoModelForCausalLM.from_pretrained(
        m.MODEL, dtype=torch.bfloat16, attn_implementation='eager', **local
    ).to('cpu').eval()
    assert model.dtype == torch.bfloat16, model.dtype

    line = m.TEXT['ko']
    assert line.count('8') == 2 and m.COPIES == 3
    unit = tokenizer.encode(line, add_special_tokens=False)
    eight, = tokenizer.encode('8', add_special_tokens=False)
    nine, = tokenizer.encode('9', add_special_tokens=False)
    indices = [i for i, token in enumerate(unit) if token == eight]
    assert len(indices) == 2
    results = {}
    for name, third, digit in [('original', line, eight),
                               ('changed', line.replace('8', '9'), nine)]:
        message = line * 2 + third
        ids, raw, codec = roundtrip(model, tokenizer, message)
        expected = unit * 3
        for i in indices:
            expected[2 * len(unit) + i] = digit
        assert ids == expected
        if name == 'original':
            common = raw[:2 * len(unit)]
        else:
            assert raw[:2 * len(unit) + indices[0]] == common + results['original']['third_surprisal'][:indices[0]]
        last = raw[2 * len(unit):]
        results[name] = dict(text=message, bytes=len(message.encode()),
                             total_bits=math.fsum(raw), third_bits=math.fsum(last),
                             digit_bits=[last[i] for i in indices], third_surprisal=last,
                             codec=codec)

    config = dict(python=platform.python_version(), platform=platform.platform(),
                  torch=str(torch.__version__), numpy=m.np.__version__,
                  transformers=m.transformers.__version__, device='cpu',
                  threads=torch.get_num_threads(), model_class=type(model).__name__,
                  dtype=str(model.dtype).removeprefix('torch.'), attention='eager', vocabulary=model.config.vocab_size,
                  cdf_total=m.M)
    output = dict(model=m.MODEL, revision=m.REVISION, start_id=m.START, config=config,
                  tokens_per_line=len(unit), digit_indices_in_third_line=indices,
                  first_two_surprisal=common, **results)
    print(json.dumps(output, allow_nan=False, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
