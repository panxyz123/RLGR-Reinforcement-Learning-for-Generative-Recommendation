"""Tiny random models with a real SID vocabulary, so the tests need no download and no GPU."""
import os
import sys

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import GenerationConfig, PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rlgr_paths import REPO  # noqa: E402

NAME = "Office_Products_5_2016-10-2018-11"
INFO = os.path.join(REPO, "data", "Amazon", "info", NAME + ".txt")
HAS_UPSTREAM = os.path.exists(INFO)
WHY = "needs MiniOneRec in third_party/, see scripts/setup.sh"


def sids():
    with open(INFO) as f:
        return list(dict.fromkeys(line.split("\t")[0].strip() for line in f))


def tokenizer():
    """Byte-level BPE trained on the training prompts, with one token per SID code."""
    t = Tokenizer(models.BPE())
    t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    with open(os.path.join(REPO, "data", "Amazon", "train", NAME + ".csv")) as f:
        text = f.read(400_000)
    t.train_from_iterator([text], trainers.BpeTrainer(vocab_size=800, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    t.add_tokens(["###", " Response", ":\n"])  # the upstream reward code looks for this marker
    t.add_tokens(sorted({c + ">" for s in sids() for c in s.split(">")[:-1]}))
    return PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<|endoftext|>", pad_token="<|endoftext|>")


def model(tok, seed=0):
    torch.manual_seed(seed)
    end = tok.eos_token_id
    m = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=4096, tie_word_embeddings=True, eos_token_id=end, bos_token_id=end))
    m.generation_config = GenerationConfig(eos_token_id=end, bos_token_id=end, pad_token_id=end)
    return m.eval()


def rollouts(tok, G=16, seed=0):
    """Left-padded prompts of different lengths, each repeated G times with random SIDs, as the trainer builds them."""
    rng = torch.Generator().manual_seed(seed)
    items = torch.tensor([tok.encode(s, add_special_tokens=False) for s in sids()])
    prompts = [tok.encode("The user has interacted with items " * k, add_special_tokens=False) for k in (1, 2, 4)]
    P, end = max(map(len, prompts)), tok.eos_token_id
    ids, mask = [], []
    for p in prompts:
        for r in torch.randint(len(items), (G,), generator=rng):
            ids.append([end] * (P - len(p)) + p + items[r].tolist() + [end, end])
            mask.append([0] * (P - len(p)) + [1] * len(p) + [1, 1, 1, 1, 0])  # padded after the first EOS
    return prompts, torch.tensor(ids), torch.tensor(mask), 5
