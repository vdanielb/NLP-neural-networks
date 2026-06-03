
import os

import torch.nn as nn

from tokenizer import SimpleTokenizer
from transformer import TransformerDecoder
from utilities import Utilities

# Hyperparameters (must match main.py)
block_size = 32
n_embd = 64
n_head = 2
n_layer = 4
ff_hidden = 100

# Which head to plot; utilities expects 2D maps so we pass one head per layer
PLOT_HEAD_IDX = 0


def load_texts(directory):
    """Load all texts from directory, ignoring files with 'test' in the name."""
    texts = []
    for filename in os.listdir(directory):
        if "test" in filename:
            continue
        filepath = os.path.join(directory, filename)
        if os.path.isfile(filepath):
            with open(filepath, "r", encoding="utf-8") as f:
                texts.append(f.read())
    return texts


class DecoderAttentionWrapper(nn.Module):
    """
    Wraps the decoder and returns (output, attn_maps) with each map (1, seq_len, seq_len)
    so utilities.sanity_check works unchanged.
    """

    def __init__(self, decoder, head_idx=0):
        super().__init__()
        self.decoder = decoder
        self.head_idx = head_idx

    def forward(self, input_ids):
        _, attn_maps = self.decoder(input_ids, return_attention=True)
        # (B, n_head, T, T) -> (B, T, T) per layer for utilities
        out_maps = [a[:, self.head_idx, :, :] for a in attn_maps]
        return None, out_maps


def main():
    print("Loading data and creating tokenizer ...")
    texts = load_texts("speechesdataset")
    tokenizer = SimpleTokenizer(" ".join(texts))
    print("Vocabulary size:", tokenizer.vocab_size)

    print("Creating decoder (untrained) ...")
    decoder = TransformerDecoder(
        vocab_size=tokenizer.vocab_size,
        block_size=block_size,
        n_embd=n_embd,
        n_head=n_head,
        n_layer=n_layer,
        padding_idx=0,
        dropout=0.1,
        ff_hidden=ff_hidden,
    )
    decoder.eval()

    model = DecoderAttentionWrapper(decoder, head_idx=PLOT_HEAD_IDX)
    utils = Utilities(tokenizer=tokenizer, model=model)

    test_sentence = "All should contribute, but the burden should not be excessive for any one group of programs or people."
    print(f"\nRunning decoder sanity check (untrained) on: '{test_sentence}'")
    utils.sanity_check(test_sentence, block_size)
    print("Decoder sanity check complete.")


if __name__ == "__main__":
    main()
