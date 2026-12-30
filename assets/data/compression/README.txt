# A railway announcement as a token stream

`measure.py` encodes an English announcement and its Korean counterpart in separate runs. Both were written for this demonstration. Each message is three exact copies, with one LF after **each** copy, including the last. The script checks UTF-8 reconstruction after a fresh arithmetic decoder has recovered the token IDs.

## Reproduce the run

Use a local Hugging Face cache containing [Qwen/Qwen3.5-0.8B at revision 2fc0636](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17). The model and tokenizer are loaded with `local_files_only=True`. The script uses CPU inference and one PyTorch thread. The reference run used Python 3.13, PyTorch 2.10.0, Transformers 5.5.4, tokenizers 0.22.2, NumPy 2.3.5, safetensors 0.7.0 and huggingface-hub 1.11.0. See `trace.json` for the recorded runtime.

```sh
HF_HUB_OFFLINE=1 python measure.py > my-trace.json
```

Use normal Python mode so the checks run. The script should terminate without an assertion error. No training, chat formatting, random sampling, temperature adjustment, or external text is involved.

## Read the measurements

- `samples.en` and `samples.ko` each contain a single copy of the input in `text`, its UTF-8 byte count in `bytes`, its token count in `tokens` and the token sequence in `pieces`. For these two examples each piece separately decodes to valid text. In general a token can end in the middle of a UTF-8 character.
- `passes[j].surprisal[i]` is the negative base-2 log probability assigned to `pieces[i]` in copy `j`. Indices start at zero. Every prediction conditions on the correct previous tokens. The initial context is one unscored `<|endoftext|>` token, ID 248044. This is an explicit experimental choice. There is no scored terminal token. The message length is carried by the packet.
- `passes[j].quantized[i]` is the cost for the same piece under the coder's integer distribution. These costs can differ substantially on unlikely tokens. The first English token, `Train`, costs 28.7143 bits under the raw probabilities and 24 bits after assigning one or more counts per token.
- `platform.index` locates the first platform digit 8 in a single copy. At this position, `platform.alt_bits[j]` measures the cost for the digit 9 (ID `platform.alternate_id`) at the very same prefix of copy j. Subtract `passes[j].surprisal[platform.index]` to get the extra ideal bits for the one digit. This is a one-step probe. Each later prediction still uses the original message with 8.
- `bits` is the sum of these values, `bpt` divides by the token count, `bpb` divides by the UTF-8 byte count and `ppl` is 2 raised to `bpt`. Perplexity is computed from the mean log loss. `total` pools the three copies with context intact. In `reset` the initial context and input sequence would be identical each time, so we repeat the first pass's costs directly. `reset` reports ideal costs only.
- `zlib_bytes` measures the full output of Python's `zlib.compress` at level 9 for the same three-copy UTF-8 message. The two codecs assume very different shared resources. The tiny messages deliberately contain long exact repetitions.

## Reconstruct a packet

The four bytes starting each packet can be checked by hand. English starts with 00 54 00 A6 in hexadecimal, giving 84 token IDs and 166 payload bits. Korean starts with 00 66 00 D6, giving 102 token IDs and 214 payload bits. Each payload ends in a byte with two zero padding bits.

The encoder takes one token step at a time with a causal cache. The model weights and output logits use bfloat16. The encoder converts the logits to float64 before computing log probabilities over the full vocabulary. For vocabulary size V it reserves one of M = 2²⁴ counts per token and divides the remaining M − V counts by cumulative probability in ID order. Boundary i is i plus the floor of (M − V) times the total probability of IDs below i. The endpoints are fixed at 0 and M. Under this distribution the cost of token i is log₂(M / countᵢ) bits. These costs sum to `codec.quantized_bits`. Individual costs can go up or down.

The interval endpoints use exact Python integers. A binary prefix of length n and value k represents the half-open cell [k / 2ⁿ, (k + 1) / 2ⁿ). The encoder chooses the smallest n whose cell fits completely inside the final interval, breaking ties in favour of smaller k. The growing integers make this a teaching implementation for short messages.

`codec.packet_hex` is a hexadecimal rendering of the binary packet. The first two bytes hold the total token count and the next two hold the number of significant payload bits, both unsigned big-endian. The payload follows, most significant bit first, with low zero bits filling the last byte. The reported `packet_bytes` includes the four-byte header and padding. It excludes shared weights, tokenizer, code, numerical conventions and any external file container. Hexadecimal text takes two characters per byte.

The decoder starts a fresh cache with the same initial token. At each step it uses the current cell's left endpoint to select a token, rescales the position within that token's interval, then feeds only the recovered token back to the model. It receives no original text or encoder-side probability tables. `verified` records equality of both the ID stream and the decoded UTF-8 bytes in this run. Other processors, library versions, or numerical kernels can shift a cumulative boundary and break compatibility. A matching local round trip does not guarantee portable packets.

## Two additional checks

Run these from the same directory and offline environment. Keep the original files if you want to compare the output from a different machine.

```sh
HF_HUB_OFFLINE=1 python -B change.py > my-change.json
HF_HUB_OFFLINE=1 python -B order.py > my-order.json
```

- change.py imports measure.py. It encodes and decodes two Korean files independently, with the platform digit changed to 9 in both sentences of the third copy in the second file. change.json records the two actual payloads, every token cost, and the byte equality checks.
- order.py scores six short Korean prefixes without sampling. order.json gives both probabilities from the full vocabulary at each blank. Only the first four prefixes rearrange the same pair of sentences. Changing the wording in the last two also changes lexical cues and tokenization.

## Follow the decoder at token 76

Place replay.py next to measure.py and change.json. Run
HF_HUB_OFFLINE=1 python -B replay.py > my-replay.json
using the same environment as above. Compare with replay.json. The two packets
are read with independent causal states. The decoder uses the left endpoint
of the dyadic cell. The slot at each step is the integer part of the current
relative coordinate times 2^24. The stored lower bound is inclusive, and the
upper bound is exclusive. The original text is used only after each complete
decode for the byte and token checks.
