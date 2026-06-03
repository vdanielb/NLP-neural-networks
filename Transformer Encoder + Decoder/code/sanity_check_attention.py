"""
Sanity check the attention implementation using the helper function from utilities.py.
Plots attention matrices (one head per layer).
"""

import os

import torch.nn as nn

from tokenizer import SimpleTokenizer
from transformer import TransformerEncoder
from utilities import Utilities

# Hyperparameters (must match main.py)
block_size = 32
n_embd = 64
n_head = 2
n_layer = 4

# Which head to plot (0 or 1); utilities expects 2D maps so we pass one head per layer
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


class EncoderAttentionWrapper(nn.Module):
    """
    Wraps the encoder and returns attention maps in shape (1, seq_len, seq_len).
    Uses a single head per layer (PLOT_HEAD_IDX).
    """

    def __init__(self, encoder, head_idx=0):
        super().__init__()
        self.encoder = encoder
        self.head_idx = head_idx

    def forward(self, input_ids):
        seq_emb, attn_maps = self.encoder(input_ids, return_attention=True)
        # Each attn_map: (batch, n_head, T, T) -> take one head -> (batch, T, T) = (1, T, T)
        out_maps = [a[:, self.head_idx, :, :] for a in attn_maps]
        return seq_emb, out_maps


def main():
    print("Loading data and creating tokenizer ...")
    texts = load_texts("speechesdataset")
    tokenizer = SimpleTokenizer(" ".join(texts))
    print("Vocabulary size:", tokenizer.vocab_size)

    print("Creating encoder ...")
    encoder = TransformerEncoder(
        vocab_size=tokenizer.vocab_size,
        block_size=block_size,
        n_embd=n_embd,
        n_head=n_head,
        n_layer=n_layer,
        padding_idx=0,
    )
    encoder.eval()

    model = EncoderAttentionWrapper(encoder, head_idx=PLOT_HEAD_IDX)
    utils = Utilities(tokenizer=tokenizer, model=model)

    test_sentence = "All should contribute, but the burden should not be excessive for any one group of programs or people."
    print(f"Running sanity check on: '{test_sentence}'")
    utils.sanity_check(test_sentence, block_size)
    print("Sanity check complete.")


if __name__ == "__main__":
    main()
