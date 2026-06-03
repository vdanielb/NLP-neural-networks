"""
Sanity check attention using utilities.py on the *trained* encoder.
Run main.py first to train and save trained_cls_model.pt, then run this script.
"""

import os

import torch
import torch.nn as nn

from tokenizer import SimpleTokenizer
from transformer import TransformerEncoder
from utilities import Utilities

# Import model classes and config from main (same architecture as training)
from main import (
    block_size,
    n_embd,
    n_head,
    n_layer,
    FeedforwardClassifier,
    EncoderClassifier,
    load_texts,
)

# Which head to plot (0 or 1)
PLOT_HEAD_IDX = 0

# Path to the saved model (produced by main.py after training)
CHECKPOINT_PATH = "trained_cls_model.pt"


class EncoderAttentionWrapper(nn.Module):
    """Wraps the encoder and returns attention maps (1, seq_len, seq_len) for utilities.py."""

    def __init__(self, encoder, head_idx=0):
        super().__init__()
        self.encoder = encoder
        self.head_idx = head_idx

    def forward(self, input_ids):
        input_ids = input_ids.to(next(self.encoder.parameters()).device)
        seq_emb, attn_maps = self.encoder(input_ids, return_attention=True)
        out_maps = [a[:, self.head_idx, :, :] for a in attn_maps]
        return seq_emb, out_maps


def main():
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"Model file not found: {CHECKPOINT_PATH}")
        print("Run main.py first to train and save the model.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading data and creating tokenizer ...")
    texts = load_texts("speechesdataset")
    tokenizer = SimpleTokenizer(" ".join(texts))
    print("Vocabulary size:", tokenizer.vocab_size)

    print("Building encoder and classifier (same architecture as main.py) ...")
    encoder = TransformerEncoder(
        vocab_size=tokenizer.vocab_size,
        block_size=block_size,
        n_embd=n_embd,
        n_head=n_head,
        n_layer=n_layer,
        padding_idx=0,
    ).to(device)
    classifier = FeedforwardClassifier().to(device)
    model = EncoderClassifier(encoder, classifier).to(device)

    print(f"Loading trained weights from {CHECKPOINT_PATH} ...")
    state = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(state)
    model.eval()

    wrapper = EncoderAttentionWrapper(encoder, head_idx=PLOT_HEAD_IDX)
    utils = Utilities(tokenizer=tokenizer, model=wrapper)

    test_sentence = "All should contribute, but the burden should not be excessive for any one group of programs or people."
    print(f"\nRunning sanity check (trained model) on: '{test_sentence}'")
    utils.sanity_check(test_sentence, block_size)
    print("Sanity check complete.")


if __name__ == "__main__":
    main()
