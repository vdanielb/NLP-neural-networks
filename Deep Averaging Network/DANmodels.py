import torch
from torch import nn
import torch.nn.functional as F
from sentiment_data import read_sentiment_examples
from torch.utils.data import Dataset

# Dataset class for handling sentiment analysis data
class SentimentDatasetDAN(Dataset):
    def __init__(self, infile, word_embeddings, train=True):
        # Read the sentiment examples from the input file
        self.examples = read_sentiment_examples(infile)
        self.word_embeddings = word_embeddings
        self.word_indexer = word_embeddings.word_indexer
        
        # Extract sentences and labels from the examples
        self.sentences = [" ".join(ex.words) for ex in self.examples]
        self.labels = [ex.label for ex in self.examples]
        
        # Vectorize the sentences using the pretrained embeddings
        self.word_indices = []
        for ex in self.examples:
            indices = []
            for word in ex.words:
                idx = self.word_indexer.index_of(word)
                if idx == -1:
                    idx = self.word_indexer.index_of("UNK")
                indices.append(idx)
            self.word_indices.append(torch.tensor(indices, dtype=torch.long))

                 
        self.labels = torch.tensor(self.labels, dtype=torch.long)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        # Return the word indices and label for the given index
        return self.word_indices[idx], self.labels[idx]


class DAN(nn.Module):
    def __init__(self, word_embeddings, hidden_size, num_layers=2, frozen=True):
        super().__init__()
        embedding_dim = word_embeddings.get_embedding_length()
        self.embeddings = word_embeddings.get_initialized_embedding_layer(frozen=frozen)

        layers = []
        input_size = embedding_dim
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(input_size, hidden_size))
            layers.append(nn.ReLU())
            input_size = hidden_size
        
        layers.append(nn.Linear(input_size, 2))
        self.classifier = nn.Sequential(*layers)
        self.log_softmax = nn.LogSoftmax(dim=1)

    def forward(self, word_indices_list):
        batch_embeddings = []
        for word_indices in word_indices_list:
            word_embs = self.embeddings(word_indices)
            avg_emb = torch.mean(word_embs, dim=0)
            batch_embeddings.append(avg_emb)
        x = torch.stack(batch_embeddings)
        x=self.classifier(x)
        return self.log_softmax(x)