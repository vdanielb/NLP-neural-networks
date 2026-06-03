"""
Sanity check decoder attention using utilities.py on the *trained* decoder.
Run main.py first (with LM training) to save trained_lm_decoder.pt, then run this script.
"""

import os

import torch
import torch.nn as nn

from tokenizer import SimpleTokenizer
from transformer import TransformerDecoder
from utilities import Utilities

from main import block_size, n_embd, n_head, n_layer, load_texts

PLOT_HEAD_IDX = 0
CHECKPOINT_PATH = "trained_lm_decoder.pt"
ff_hidden = 100


class DecoderAttentionWrapper(nn.Module):
    """Wraps the decoder and returns (output, attn_maps) as (1, T, T) per layer for utilities."""

    def __init__(self, decoder, head_idx=0):
        super().__init__()
        self.decoder = decoder
        self.head_idx = head_idx

    def forward(self, input_ids):
        input_ids = input_ids.to(next(self.decoder.parameters()).device)
        _, attn_maps = self.decoder(input_ids, return_attention=True)
        out_maps = [a[:, self.head_idx, :, :] for a in attn_maps]
        return None, out_maps


def main():
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"Decoder checkpoint not found: {CHECKPOINT_PATH}")
        print("Run main.py first (with LM training) to pretrain and save the decoder.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading data and creating tokenizer ...")
    texts = load_texts("speechesdataset")
    tokenizer = SimpleTokenizer(" ".join(texts))
    print("Vocabulary size:", tokenizer.vocab_size)

    print("Building decoder and loading trained weights ...")
    decoder = TransformerDecoder(
        vocab_size=tokenizer.vocab_size,
        block_size=block_size,
        n_embd=n_embd,
        n_head=n_head,
        n_layer=n_layer,
        padding_idx=0,
        dropout=0.1,
        ff_hidden=ff_hidden,
    ).to(device)
    decoder.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    decoder.eval()

    model = DecoderAttentionWrapper(decoder, head_idx=PLOT_HEAD_IDX)
    utils = Utilities(tokenizer=tokenizer, model=model)

    test_sentence = "All should contribute, but the burden should not be excessive for any one group of programs or people."
    print(f"\nRunning decoder sanity check (trained) on: '{test_sentence}'")
    utils.sanity_check(test_sentence, block_size)
    print("Decoder sanity check complete.")


if __name__ == "__main__":
    main()
