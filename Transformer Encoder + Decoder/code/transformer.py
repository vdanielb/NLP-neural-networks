# add all  your Encoder and Decoder code here

import math
import torch
import torch.nn as nn


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention. Returns output and attention weights (for sanity check)."""

    def __init__(self, n_embd, n_head, dropout=0.1):
        super().__init__()
        assert n_embd % n_head == 0, "n_embd must be divisible by n_head"
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.scale = self.head_dim ** -0.5

        self.W_q = nn.Linear(n_embd, n_embd)
        self.W_k = nn.Linear(n_embd, n_embd)
        self.W_v = nn.Linear(n_embd, n_embd)
        self.W_o = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, padding_mask=None):
        """
        x: (batch, seq_len, n_embd)
        padding_mask: (batch, seq_len), True where position is padding (should be masked out)
        Returns: (output, attn_weights) where attn_weights (batch, n_head, seq_len, seq_len)
        """
        B, T, C = x.shape
        q = self.W_q(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)   # (B, n_head, T, head_dim)
        k = self.W_k(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.W_v(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        attn_scores = (q @ k.transpose(-2, -1)) * self.scale   # (B, n_head, T, T)
        if padding_mask is not None:
            # Mask out positions where key is padding: (B, 1, 1, T) so we broadcast over heads and query positions
            attn_scores = attn_scores.masked_fill(padding_mask.unsqueeze(1).unsqueeze(2), float('-inf'))
        attn_weights = self.dropout(torch.softmax(attn_scores, dim=-1))

        out = (attn_weights @ v).transpose(1, 2).contiguous().view(B, T, C)
        out = self.W_o(out)
        return out, attn_weights


class FeedForward(nn.Module):
    """Position-wise feed-forward network."""

    def __init__(self, n_embd, dropout=0.1, expansion=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, expansion * n_embd),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(expansion * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class EncoderLayer(nn.Module):
    """Single transformer encoder layer: self-attention + residual + LN, then FF + residual + LN."""

    def __init__(self, n_embd, n_head, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadSelfAttention(n_embd, n_head, dropout)
        self.ff = FeedForward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, padding_mask=None):
        attn_out, attn_weights = self.attn(self.ln1(x), padding_mask)
        x = x + self.dropout(attn_out)
        x = x + self.dropout(self.ff(self.ln2(x)))
        return x, attn_weights


class TransformerEncoder(nn.Module):
    """
    Transformer encoder with token and positional embeddings.
    Returns (sequence_embeddings, attention_maps) so that the classifier can use
    mean over sequence and utilities can sanity-check attention.
    """

    def __init__(self, vocab_size, block_size, n_embd, n_head, n_layer, padding_idx=0, dropout=0.1):
        super().__init__()
        self.block_size = block_size
        self.n_embd = n_embd
        self.token_embedding = nn.Embedding(vocab_size, n_embd, padding_idx=padding_idx)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList([
            EncoderLayer(n_embd, n_head, dropout) for _ in range(n_layer)
        ])
        self.ln_f = nn.LayerNorm(n_embd)

    def forward(self, input_ids, return_attention=True):
        """
        input_ids: (batch, seq_len) long tensor, 0 = padding
        Returns:
            sequence_embeddings: (batch, seq_len, n_embd)
            attention_maps: list of (batch, n_head, seq_len, seq_len) per layer (for sanity check)
        """
        B, T = input_ids.shape
        assert T <= self.block_size, f"Sequence length {T} > block_size {self.block_size}"

        positions = torch.arange(T, device=input_ids.device, dtype=torch.long)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.dropout(x)

        padding_mask = (input_ids == 0)   # (B, T), True where padding

        attention_maps = []
        for layer in self.layers:
            x, attn_weights = layer(x, padding_mask)
            attention_maps.append(attn_weights)

        x = self.ln_f(x)

        if return_attention:
            return x, attention_maps
        return x, []


# ---------------------------------------------------------------------------
# Decoder (causal / masked self-attention for language modeling)
# ---------------------------------------------------------------------------

class CausalMultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention with causal mask: position i cannot attend to j if j > i."""

    def __init__(self, n_embd, n_head, dropout=0.1):
        super().__init__()
        assert n_embd % n_head == 0, "n_embd must be divisible by n_head"
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.scale = self.head_dim ** -0.5

        self.W_q = nn.Linear(n_embd, n_embd)
        self.W_k = nn.Linear(n_embd, n_embd)
        self.W_v = nn.Linear(n_embd, n_embd)
        self.W_o = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, padding_mask=None):
        """
        x: (batch, seq_len, n_embd)
        padding_mask: (batch, seq_len), True where position is padding (optional)
        Returns: (output, attn_weights)
        """
        B, T, C = x.shape
        q = self.W_q(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.W_k(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.W_v(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        attn_scores = (q @ k.transpose(-2, -1)) * self.scale   # (B, n_head, T, T)
        # Causal mask: position i cannot attend to j if j > i
        causal_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        attn_scores = attn_scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float('-inf'))
        if padding_mask is not None:
            attn_scores = attn_scores.masked_fill(padding_mask.unsqueeze(1).unsqueeze(2), float('-inf'))
        attn_weights = self.dropout(torch.softmax(attn_scores, dim=-1))

        out = (attn_weights @ v).transpose(1, 2).contiguous().view(B, T, C)
        out = self.W_o(out)
        return out, attn_weights


class DecoderFeedForward(nn.Module):
    """Feedforward for decoder: n_embd -> hidden (100) -> n_embd, ReLU."""

    def __init__(self, n_embd, hidden=100, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class DecoderLayer(nn.Module):
    """Single decoder layer: causal self-attention + residual + LN, then FF + residual + LN."""

    def __init__(self, n_embd, n_head, dropout=0.1, ff_hidden=100):
        super().__init__()
        self.attn = CausalMultiHeadSelfAttention(n_embd, n_head, dropout)
        self.ff = DecoderFeedForward(n_embd, hidden=ff_hidden, dropout=dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, padding_mask=None):
        attn_out, attn_weights = self.attn(self.ln1(x), padding_mask)
        x = x + self.dropout(attn_out)
        x = x + self.dropout(self.ff(self.ln2(x)))
        return x, attn_weights


class TransformerDecoder(nn.Module):
    """
    Transformer decoder for language modeling: token + position embeddings,
    stacked decoder layers (causal self-attention + FF), then LM head.
    forward(input_ids, targets=None): if targets given, returns cross-entropy loss; else returns logits.
    """

    def __init__(self, vocab_size, block_size, n_embd, n_head, n_layer, padding_idx=0, dropout=0.1, ff_hidden=100):
        super().__init__()
        self.block_size = block_size
        self.n_embd = n_embd
        self.token_embedding = nn.Embedding(vocab_size, n_embd, padding_idx=padding_idx)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList([
            DecoderLayer(n_embd, n_head, dropout, ff_hidden=ff_hidden) for _ in range(n_layer)
        ])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

    def forward(self, input_ids, targets=None, return_attention=False):
        """
        input_ids: (batch, seq_len)
        targets: (batch, seq_len) optional; if provided, return cross-entropy loss (for perplexity / training)
        return_attention: if True and targets is None, return (logits, attn_maps) for sanity check.
        Returns: logits or (logits, attn_maps) or loss scalar.
        """
        B, T = input_ids.shape
        assert T <= self.block_size

        positions = torch.arange(T, device=input_ids.device, dtype=torch.long)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.dropout(x)

        padding_mask = (input_ids == 0)
        attention_maps = [] if return_attention else None

        for layer in self.layers:
            x, attn_weights = layer(x, padding_mask)
            if return_attention:
                attention_maps.append(attn_weights)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is not None:
            loss = nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=0,
            )
            return loss
        if return_attention:
            return logits, attention_maps
        return logits
