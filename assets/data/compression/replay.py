"""Decode the two recorded packets and inspect the exact decision at token 76.

Place beside measure.py and change.json. Run HF_HUB_OFFLINE=1 python -B replay.py.
The decoder receives the binary packet, tokenizer and shared model only.
"""
import json
import math
from pathlib import Path
import struct

import measure as m


def replay(packet, tokenizer, model):
    total, significant = struct.unpack(">HH", packet[:4])
    assert len(packet) == 4 + (significant + 7) // 8
    num = int.from_bytes(packet[4:], "big") >> (-significant % 8)
    den = 1 << significant
    stream = m.predictions(model)
    prev, restored, probe = None, [], {}
    for step in range(1, total + 1):
        logq, cdf = stream.send(prev)
        tick, remainder = divmod(num * m.M, den)
        prev = int(cdf.searchsorted(tick, side="right")) - 1
        lo, hi = int(cdf[prev]), int(cdf[prev+1])
        assert lo <= tick < hi
        if step == 76:
            probe = dict(step=step, prefix=tokenizer.decode(restored), tick=tick,
                         selected_id=prev, most_likely_id=int(logq.argmax()), candidates={})
            for digit in ("8", "9"):
                i, = tokenizer.encode(digit, add_special_tokens=False)
                probe["candidates"][digit] = dict(
                    id=i, probability=math.exp(float(logq[i])),
                    left=int(cdf[i]), right=int(cdf[i+1]))
        num, den = (tick - lo) * den + remainder, (hi - lo) * den
        assert 0 <= num < den
        restored.append(prev)
    text = tokenizer.decode(restored, clean_up_tokenization_spaces=False)
    return restored, text, probe


@m.torch.inference_mode()
def main():
    m.torch.set_num_threads(1)
    m.torch.use_deterministic_algorithms(True)
    source = json.loads(Path(__file__).with_name("change.json").read_text(encoding="utf-8"))
    assert (source["model"], source["revision"]) == (m.MODEL, m.REVISION)
    opts = dict(local_files_only=True, trust_remote_code=False, revision=m.REVISION)
    tokenizer = m.AutoTokenizer.from_pretrained(m.MODEL, **opts)
    model = m.AutoModelForCausalLM.from_pretrained(
        m.MODEL, dtype=m.torch.bfloat16, attn_implementation="eager", **opts
    ).to("cpu").eval()
    assert model.dtype == m.torch.bfloat16, model.dtype
    out = dict(model=m.MODEL, revision=m.REVISION, counts=m.M, packets={})
    for key, digit in [("original", "8"), ("changed", "9")]:
        record = source[key]
        packet = bytes.fromhex(record["codec"]["packet_hex"])
        ids, text, probe = replay(packet, tokenizer, model)
        # The source text is consulted only after decoding, for verification.
        assert ids == tokenizer.encode(record["text"], add_special_tokens=False)
        assert text.encode() == record["text"].encode()
        assert probe["selected_id"] == probe["candidates"][digit]["id"]
        assert probe["most_likely_id"] == probe["candidates"]["8"]["id"]
        out["packets"][key] = dict(bytes=len(packet), verified=True, **probe)
    a,b = out["packets"].values()
    assert a["prefix"] == b["prefix"] and a["candidates"] == b["candidates"]
    print(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
