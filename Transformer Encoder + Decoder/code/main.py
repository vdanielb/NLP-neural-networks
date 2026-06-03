import argparse
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence

from tokenizer import SimpleTokenizer
from dataset import SpeechesClassificationDataset, LanguageModelingDataset
from transformer import TransformerEncoder, TransformerDecoder


seed = 42

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

""" Hyperparameters to use for training to roughly match 
the numbers mentioned in the assignment description """
batch_size = 16  # Number of independent sequences  we will process in parallel
block_size = 32  # Maximum context length for predictions
learning_rate = 1e-3  # Learning rate for the optimizer
n_embd = 64  # Embedding dimension
n_head = 2  # Number of attention heads
n_layer = 4  # Number of transformer layers


eval_interval = 100  # How often to evaluate train and test perplexity during training
max_iters = 500 # For language modeling, we can process all the batches for the entire dataset, but that takes a while, so we'll limit it to 500 iterations. For batch size of 16 and block size of  32, this is roughly, this is  500 * 16 * 32 = 256000 tokens, SOTA LMs are trained on trillions of tokens, so this is a very small dataset.
eval_iters = 200  # Number of iterations to evaluate perplexity on the test set


## classifier training hyperparameters. It is a simple 1 hidden layer feedforward network, with input 
## size of 64, hidden size of 100 and output size of 3.

n_input = 64  # Input size for the classifier, should match the embedding size of the transformer
n_hidden = 100  # Hidden size for the classifier
n_output = 3  # Output size for the classifier, we have 3 classes
epochs_CLS = 15 # epochs for classifier training


class FeedforwardClassifier(nn.Module):
    """
    One-hidden-layer feedforward classifier. Receives the pooled encoder output
    (mean over sequence) and predicts the politician class.
    """

    def __init__(self, n_input=n_input, n_hidden=n_hidden, n_output=n_output):
        super().__init__()
        self.fc1 = nn.Linear(n_input, n_hidden)
        self.fc2 = nn.Linear(n_hidden, n_output)
        self.relu = nn.ReLU()

    def forward(self, x):
        """
        x: (batch, n_input) — e.g. mean encoder output
        Returns: (batch, n_output) logits (no softmax; use CrossEntropyLoss).
        """
        x = self.relu(self.fc1(x))
        return self.fc2(x)


class EncoderClassifier(nn.Module):
    """
    Encoder + mean pool + feedforward classifier. Use this for training and
    for compute_classifier_accuracy so that model(X) returns logits.
    """

    def __init__(self, encoder, classifier):
        super().__init__()
        self.encoder = encoder
        self.classifier = classifier

    def forward(self, input_ids):
        seq_emb, _ = self.encoder(input_ids, return_attention=True)
        pooled = seq_emb.mean(dim=1)  # (batch, n_embd)
        return self.classifier(pooled)


def load_texts(directory):
    """
    This function loads all texts from the specified directory, ignoring any files with "test" in their name. The text is used for "training" the tokenizer. Since our tokenizer is simple, we don't need to do any training, but we still need to ignore the test data. 
    """

    texts = []
    files = os.listdir(directory)
    for filename in files: 
        if "test" in filename:  ## don't "read test files"
            continue
        with open(os.path.join(directory, filename), 'r', encoding='utf-8') as file:
            texts.append(file.read())
    return texts



def collate_batch(batch):
    """ Collate a batch of data into a single tensor with padding."""
    data, labels = zip(*batch)  # Separate the data and labels
    # Pad sequences to the fixed length
    padded_sequences = pad_sequence(data, batch_first=True, padding_value=0)
    padded_sequences = padded_sequences[:, :block_size]  # Truncate if longer
    # Add padding if shorter
    padded_sequences = torch.nn.functional.pad(padded_sequences, (0, max(0, block_size - padded_sequences.shape[1])), "constant", 0)
    labels = torch.stack(labels)  
    return padded_sequences, labels

def compute_classifier_accuracy(classifier, data_loader):
    """ Compute the accuracy of the classifier on the data in data_loader."""
    classifier.eval()
    total_correct = 0
    total_samples = 0
    with torch.no_grad():
        for X, Y in data_loader:
            X, Y = X.to(device), Y.to(device)
            outputs = classifier(X)
            _, predicted = torch.max(outputs.data, 1)
            total_correct += (predicted == Y).sum().item()
            total_samples += Y.size(0)
    accuracy = (100 * total_correct / total_samples)
    classifier.train()
    return accuracy


def compute_perplexity(decoderLMmodel, data_loader, eval_iters=100):
    """Compute perplexity of the decoder on the data in data_loader (cross-entropy -> exp(mean loss))."""
    decoderLMmodel.eval()
    losses = []
    with torch.no_grad():
        for X, Y in data_loader:
            X, Y = X.to(device), Y.to(device)
            loss = decoderLMmodel(X, Y)
            losses.append(loss.item())
            if len(losses) >= eval_iters:
                break
    losses = torch.tensor(losses)
    mean_loss = losses.mean()
    perplexity = torch.exp(mean_loss).item()
    decoderLMmodel.train()
    return perplexity

def main():
    parser = argparse.ArgumentParser(description="Train encoder+classifier (Part 1) and/or decoder LM (Part 2). Default: run both.")
    parser.add_argument("--only", choices=["cls", "lm"], default=None, help="Run only classification (cls) or only language model (lm). Omit to run both.")
    args = parser.parse_args()
    run_cls = args.only is None or args.only == "cls"
    run_lm = args.only is None or args.only == "lm"

    print("Loading data and creating tokenizer ...")
    texts = load_texts('speechesdataset')
    tokenizer = SimpleTokenizer(' '.join(texts)) # create a tokenizer from the data
    print("Vocabulary size is", tokenizer.vocab_size)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    if run_cls:
        train_CLS_dataset = SpeechesClassificationDataset(tokenizer, "speechesdataset/train_CLS.tsv")
        train_CLS_loader = DataLoader(train_CLS_dataset, batch_size=batch_size, collate_fn=collate_batch, shuffle=True)
        # Part 1.5: evaluation on test set (assignment: test_CLS.txt; fallback to test_CLS.tsv if present)
        test_CLS_path = "speechesdataset/test_CLS.txt"
        if not os.path.exists(test_CLS_path):
            test_CLS_path = "speechesdataset/test_CLS.tsv"
        test_CLS_dataset = SpeechesClassificationDataset(tokenizer, test_CLS_path)
        test_CLS_loader = DataLoader(test_CLS_dataset, batch_size=batch_size, collate_fn=collate_batch, shuffle=False)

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
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

        print("Training encoder + classifier jointly ...")
        for epoch in range(epochs_CLS):
            model.train()
            for xb, yb in train_CLS_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = nn.functional.cross_entropy(logits, yb)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            train_acc = compute_classifier_accuracy(model, train_CLS_loader)
            test_acc = compute_classifier_accuracy(model, test_CLS_loader)
            print(f"Epoch {epoch + 1}/{epochs_CLS}  Train accuracy: {train_acc:.2f}%  Test accuracy: {test_acc:.2f}%")

        # Part 1.5: final accuracy on test set
        final_test_acc = compute_classifier_accuracy(model, test_CLS_loader)
        print(f"Final test accuracy (on {test_CLS_path}): {final_test_acc:.2f}%")

        # Save trained model for sanity_check_trained.py
        torch.save(model.state_dict(), "trained_cls_model.pt")
        print("Saved trained model to trained_cls_model.pt")

    if run_lm:
        inputfile = "speechesdataset/train_LM.txt"
        with open(inputfile, 'r', encoding='utf-8') as f:
            lmtrainText = f.read()
        train_LM_dataset = LanguageModelingDataset(tokenizer, lmtrainText, block_size)
        train_LM_loader = DataLoader(train_LM_dataset, batch_size=batch_size, shuffle=True)

        # Test LM loaders for perplexity reporting (test_LM_obama.txt, test_LM_wbush.txt, test_LM_hbush.txt)
        test_LM_files = [
            ("speechesdataset/test_LM_obama.txt", "obama"),
            ("speechesdataset/test_LM_wbush.txt", "wbush"),
            ("speechesdataset/test_LM_hbush.txt", "hbush"),
        ]
        test_LM_loaders = []
        for path, name in test_LM_files:
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read()
                ds = LanguageModelingDataset(tokenizer, text, block_size)
                test_LM_loaders.append((DataLoader(ds, batch_size=batch_size, shuffle=False), name))
            else:
                test_LM_loaders.append((None, name))

        # Part 2.2: decoder pretraining on language modeling (next-word prediction, cross-entropy loss)
        decoder = TransformerDecoder(
            vocab_size=tokenizer.vocab_size,
            block_size=block_size,
            n_embd=n_embd,
            n_head=n_head,
            n_layer=n_layer,
            padding_idx=0,
            dropout=0.1,
            ff_hidden=100,
        ).to(device)
        optimizer_lm = torch.optim.Adam(decoder.parameters(), lr=learning_rate)

        print("Pretraining decoder on language modeling (max_iters=%d) ..." % max_iters)
        for i, (xb, yb) in enumerate(train_LM_loader):
            if i >= max_iters:
                break
            xb, yb = xb.to(device), yb.to(device)
            loss = decoder(xb, yb)
            optimizer_lm.zero_grad()
            loss.backward()
            optimizer_lm.step()
            if (i + 1) % eval_interval == 0:
                train_ppl = compute_perplexity(decoder, train_LM_loader, eval_iters=eval_iters)
                line = f"  Iter {i + 1}/{max_iters}  Train perplexity: {train_ppl:.2f}"
                for loader, name in test_LM_loaders:
                    if loader is not None and len(loader) > 0:
                        ppl = compute_perplexity(decoder, loader, eval_iters=eval_iters)
                        line += f"  Test {name}: {ppl:.2f}"
                print(line)

        # Final perplexity after all 500 iterations
        print("Final perplexity (after 500 iterations):")
        train_ppl = compute_perplexity(decoder, train_LM_loader, eval_iters=eval_iters)
        print(f"  Train: {train_ppl:.2f}")
        for loader, name in test_LM_loaders:
            if loader is not None and len(loader) > 0:
                ppl = compute_perplexity(decoder, loader, eval_iters=eval_iters)
                print(f"  Test {name}: {ppl:.2f}")
            else:
                print(f"  Test {name}: (file not found)")

        print("Decoder pretraining done.")
        torch.save(decoder.state_dict(), "trained_lm_decoder.pt")
        print("Saved decoder to trained_lm_decoder.pt")




if __name__ == "__main__":
    main()
