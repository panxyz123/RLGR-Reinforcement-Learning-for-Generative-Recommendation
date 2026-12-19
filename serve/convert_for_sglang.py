"""Convert an RLGR checkpoint into the layout SGLang's native generative-retrieval beam search expects (SGLang >= 1.0.0).

SGLang's Trie-Head needs the SID token for depth d and code c at id token_start + d * codebook_size + c. MiniOneRec adds
the SID tokens in string order (<a_0>, <a_1>, <a_10>, ...) and only for codes in use, so this script:
1. moves the SID rows of the (tied) embedding and output head to that layout, and gives codes never used a zero row;
2. rewrites the SID entries of the tokenizer to the new ids;
3. writes trie_output_head.safetensors (the catalogue as CSR arrays of codes) and sets beam_trie_output_head in config.json.

Usage: python serve/convert_for_sglang.py --src ckpt/sft_full --dst ckpt/sft_full_sglang --index <MiniOneRec>/data/Amazon/index/Office_Products.index.json
Check afterwards with eval_exact.py on the new checkpoint; ranks should match the original's (see serve/README.md).
"""
import argparse
import json
import os
import re
import shutil

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM

SID = re.compile(r"^<([a-z])_(\d+)>$")


def read_sids(index_file):
    """Unique SIDs as tuples of three token strings, and the level letter of each depth."""
    with open(index_file) as f:
        sids = sorted({tuple(v) for v in json.load(f).values()})
    assert all(len(s) == 3 for s in sids), "expected 3-token SIDs"
    letters = [SID.match(sids[0][d]).group(1) for d in range(3)]
    for s in sids:
        assert [SID.match(t).group(1) for t in s] == letters, f"unexpected SID {s}"
    return sids, letters


def code(token):
    return int(SID.match(token).group(2))


def trie_tensors(sids):
    """CSR arrays of codes: sorted unique roots, their sorted unique level-1 children, and sorted level-2 children."""
    tree = {}
    for a, b, c in sids:
        tree.setdefault(code(a), {}).setdefault(code(b), set()).add(code(c))
    roots, l1, l1_off, l2, l2_off = [], [], [0], [], [0]
    for a in sorted(tree):
        roots.append(a)
        for b in sorted(tree[a]):
            l1.append(b)
            l2.extend(sorted(tree[a][b]))
            l2_off.append(len(l2))
        l1_off.append(len(l1))
    t = lambda x: torch.tensor(x, dtype=torch.int32)
    return {"root_token_ids": t(roots), "level1_token_ids": t(l1), "level1_offsets": t(l1_off),
            "level2_token_ids": t(l2), "level2_offsets": t(l2_off)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--index", required=True, help="MiniOneRec <category>.index.json")
    a = ap.parse_args()
    assert not os.path.exists(a.dst), f"{a.dst} exists"

    sids, letters = read_sids(a.index)
    cb = max(code(t) for s in sids for t in s) + 1
    with open(os.path.join(a.src, "tokenizer.json")) as f:
        tok_json = json.load(f)
    added = tok_json["added_tokens"]
    old = {x["content"]: x["id"] for x in added if SID.match(x["content"])}
    start = min(old.values())
    assert all(SID.match(x["content"]) for x in added if x["id"] >= start), "non-SID tokens after the SID block"
    assert sorted(old.values()) == list(range(start, start + len(old))), "SID ids are not one block"
    new_id = lambda t: start + letters.index(SID.match(t).group(1)) * cb + code(t)
    assert all(SID.match(t).group(1) in letters and code(t) < cb for t in old), "SID token outside the codebooks"
    rows = start + 3 * cb
    print(f"{len(old)} SID tokens at {start}..{start + len(old) - 1} -> {3 * cb} slots ({cb} codes x 3) at {start}..{rows - 1}")

    model = AutoModelForCausalLM.from_pretrained(a.src, dtype="auto")
    tied = model.config.tie_word_embeddings
    mats = [model.get_input_embeddings().weight] + ([] if tied else [model.get_output_embeddings().weight])
    new_mats = []
    for w in mats:
        nw = torch.zeros(rows, w.shape[1], dtype=w.dtype)
        nw[:start] = w[:start]
        for t, i in old.items():
            nw[new_id(t)] = w[i]
        new_mats.append(nw)
    model.resize_token_embeddings(rows, mean_resizing=False)
    with torch.no_grad():
        model.get_input_embeddings().weight.copy_(new_mats[0])
        if not tied:
            model.get_output_embeddings().weight.copy_(new_mats[1])
    model.config.vocab_size = rows
    model.config.beam_trie_output_head = True
    model.save_pretrained(a.dst, safe_serialization=True)

    # Tokenizer: replace the SID entries with all 3 * cb slots at their new ids
    slots = [f"<{letters[d]}_{c}>" for d in range(3) for c in range(cb)]
    template = next(x for x in added if SID.match(x["content"]))
    tok_json["added_tokens"] = [x for x in added if not SID.match(x["content"])] + [
        dict(template, id=start + k, content=t) for k, t in enumerate(slots)]
    with open(os.path.join(a.dst, "tokenizer.json"), "w") as f:
        json.dump(tok_json, f, ensure_ascii=False, indent=2)
    with open(os.path.join(a.src, "tokenizer_config.json")) as f:
        cfg = json.load(f)
    dec = cfg.get("added_tokens_decoder", {})
    tmpl = next((v for v in dec.values() if SID.match(v["content"])), None)
    dec = {k: v for k, v in dec.items() if not SID.match(v["content"])}
    if tmpl is not None:
        dec.update({str(start + k): dict(tmpl, content=t) for k, t in enumerate(slots)})
    cfg["added_tokens_decoder"] = dec
    with open(os.path.join(a.dst, "tokenizer_config.json"), "w") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    if os.path.exists(os.path.join(a.src, "added_tokens.json")):
        with open(os.path.join(a.src, "added_tokens.json")) as f:
            at = {k: v for k, v in json.load(f).items() if not SID.match(k)}
        at.update({t: start + k for k, t in enumerate(slots)})
        with open(os.path.join(a.dst, "added_tokens.json"), "w") as f:
            json.dump(at, f, ensure_ascii=False, indent=2)
    for name in os.listdir(a.src):  # vocab, merges, special tokens map, generation config
        if name.endswith((".json", ".txt")) and not os.path.exists(os.path.join(a.dst, name)):
            shutil.copy(os.path.join(a.src, name), a.dst)

    meta = {"format_version": "1", "token_start": str(start), "codebook_size": str(cb), "num_codebooks": "3"}
    save_file(trie_tensors(sids), os.path.join(a.dst, "trie_output_head.safetensors"), metadata=meta)
    check(a.src, a.dst, sids, old, new_id)
    print(f"saved to {a.dst}")


def check(src, dst, sids, old, new_id):
    """Tokenizer and weights: every SID encodes to its new ids, other text is unchanged, and moved rows are equal."""
    from transformers import AutoTokenizer
    t0, t1 = AutoTokenizer.from_pretrained(src), AutoTokenizer.from_pretrained(dst)
    for s in sids:
        assert t1.encode("".join(s), add_special_tokens=False) == [new_id(t) for t in s], s
    text = "The user has interacted with items " + ", ".join("".join(s) for s in sids[:5]) + " in chronological order."
    remap = {i: new_id(t) for t, i in old.items()}
    assert [remap.get(i, i) for i in t0.encode(text, add_special_tokens=False)] == t1.encode(text, add_special_tokens=False)
    m0 = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32)
    m1 = AutoModelForCausalLM.from_pretrained(dst, dtype=torch.float32)
    w0, w1 = m0.get_input_embeddings().weight, m1.get_input_embeddings().weight
    assert torch.equal(w0[: min(old.values())], w1[: min(old.values())])
    assert all(torch.equal(w0[i], w1[new_id(t)]) for t, i in old.items())
    ids = torch.tensor([t0.encode(text, add_special_tokens=False)])
    with torch.no_grad():
        l0 = m0(ids).logits[0, -1]
        l1 = m1(torch.tensor([[remap.get(i, i) for i in ids[0].tolist()]])).logits[0, -1]
    idx0 = torch.tensor(list(old.values()))
    idx1 = torch.tensor([new_id(t) for t in old])
    d = (l0[idx0] - l1[idx1]).abs().max().item()
    # The unused code slots have zero rows, so they add exp(0) each to the full-vocabulary normalizer
    dlp = (l0.log_softmax(-1)[idx0] - l1.log_softmax(-1)[idx1]).abs().max().item()
    print(f"check passed: {len(sids)} SIDs encode to the new ids; max SID logit difference {d:.2e}, "
          f"log-probability difference {dlp:.2e} (from the unused slots in the normalizer)")
    assert d < 1e-3


if __name__ == "__main__":
    main()
