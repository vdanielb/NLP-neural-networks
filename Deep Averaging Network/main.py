# models.py

import torch
from torch import nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import CountVectorizer
from sentiment_data import read_sentiment_examples, read_word_embeddings, WordEmbeddings, WordEmbeddings
from utils import Indexer
from torch.utils.data import Dataset, DataLoader
import time
import argparse
import matplotlib.pyplot as plt
import os
import numpy as np
from torch.utils.data import DataLoader
from BOWmodels import SentimentDatasetBOW, NN2BOW, NN3BOW
from DANmodels import SentimentDatasetDAN, DAN


# Training function
def train_epoch(data_loader, model, loss_fn, optimizer):
    size = len(data_loader.dataset)
    num_batches = len(data_loader)
    model.train()
    train_loss, correct = 0, 0
    for batch, (X, y) in enumerate(data_loader):
        X = X.float()

        # Compute prediction error
        pred = model(X)
        loss = loss_fn(pred, y)
        train_loss += loss.item()
        correct += (pred.argmax(1) == y).type(torch.float).sum().item()

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    average_train_loss = train_loss / num_batches
    accuracy = correct / size
    return accuracy, average_train_loss


# Evaluation function
def eval_epoch(data_loader, model, loss_fn, optimizer):
    size = len(data_loader.dataset)
    num_batches = len(data_loader)
    model.eval()
    eval_loss = 0
    correct = 0
    for batch, (X, y) in enumerate(data_loader):
        X = X.float()

        # Compute prediction error
        pred = model(X)
        loss = loss_fn(pred, y)
        eval_loss += loss.item()
        correct += (pred.argmax(1) == y).type(torch.float).sum().item()

    average_eval_loss = eval_loss / num_batches
    accuracy = correct / size
    return accuracy, average_eval_loss


# Experiment function to run training and evaluation for multiple epochs
def experiment(model, train_loader, test_loader):
    loss_fn = nn.NLLLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

    all_train_accuracy = []
    all_test_accuracy = []
    for epoch in range(100):
        train_accuracy, train_loss = train_epoch(train_loader, model, loss_fn, optimizer)
        all_train_accuracy.append(train_accuracy)

        test_accuracy, test_loss = eval_epoch(test_loader, model, loss_fn, optimizer)
        all_test_accuracy.append(test_accuracy)

        if epoch % 10 == 9:
            print(f'Epoch #{epoch + 1}: train accuracy {train_accuracy:.3f}, dev accuracy {test_accuracy:.3f}')
    
    return all_train_accuracy, all_test_accuracy


def main():

    # Set up argument parser
    parser = argparse.ArgumentParser(description='Run model training based on specified model type')
    parser.add_argument('--model', type=str, required=True, help='Model type to train (e.g., BOW)')

    # Parse the command-line arguments
    args = parser.parse_args()

    # Load dataset
    start_time = time.time()

    train_data = SentimentDatasetBOW("data/train.txt")
    dev_data = SentimentDatasetBOW("data/dev.txt", vectorizer=train_data.vectorizer, train=False)
    train_loader = DataLoader(train_data, batch_size=16, shuffle=True)
    test_loader = DataLoader(dev_data, batch_size=16, shuffle=False)

    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Data loaded in : {elapsed_time} seconds")


    # Check if the model type is "BOW"
    if args.model == "BOW":
        # Train and evaluate NN2
        start_time = time.time()
        print('\n2 layers:')
        nn2_train_accuracy, nn2_test_accuracy = experiment(NN2BOW(input_size=512, hidden_size=100), train_loader, test_loader)

        # Train and evaluate NN3
        print('\n3 layers:')
        nn3_train_accuracy, nn3_test_accuracy = experiment(NN3BOW(input_size=512, hidden_size=100), train_loader, test_loader)

        # Plot the training accuracy
        plt.figure(figsize=(8, 6))
        plt.plot(nn2_train_accuracy, label='2 layers')
        plt.plot(nn3_train_accuracy, label='3 layers')
        plt.xlabel('Epochs')
        plt.ylabel('Training Accuracy')
        plt.title('Training Accuracy for 2, 3 Layer Networks')
        plt.legend()
        plt.grid()

        # Save the training accuracy figure
        training_accuracy_file = 'train_accuracy.png'
        plt.savefig(training_accuracy_file)
        print(f"\n\nTraining accuracy plot saved as {training_accuracy_file}")

        # Plot the testing accuracy
        plt.figure(figsize=(8, 6))
        plt.plot(nn2_test_accuracy, label='2 layers')
        plt.plot(nn3_test_accuracy, label='3 layers')
        plt.xlabel('Epochs')
        plt.ylabel('Dev Accuracy')
        plt.title('Dev Accuracy for 2 and 3 Layer Networks')
        plt.legend()
        plt.grid()

        # Save the testing accuracy figure
        testing_accuracy_file = 'dev_accuracy.png'
        plt.savefig(testing_accuracy_file)
        print(f"Dev accuracy plot saved as {testing_accuracy_file}\n\n")

        # plt.show()

    elif args.model == "DAN":
        os.makedirs("graphs/DANmodel", exist_ok=True)
        
        def create_random_embeddings(reference_embeddings, embedding_dim=300):
            word_indexer = reference_embeddings.word_indexer
            vocab_size = len(word_indexer)
            random_vectors = np.random.normal(0, 0.1, (vocab_size, embedding_dim)).astype(np.float32)
            return WordEmbeddings(word_indexer, random_vectors)
        
        def collate_fn(batch):
            word_indices_list = [item[0] for item in batch]
            labels = torch.stack([item[1] for item in batch])
            return word_indices_list, labels

        def train_epoch_dan(data_loader, model, loss_fn, optimizer):
            size = len(data_loader.dataset)
            num_batches = len(data_loader)
            model.train()
            train_loss, correct = 0, 0
            for batch, (X, y) in enumerate(data_loader):
                pred = model(X)
                loss = loss_fn(pred, y)
                train_loss += loss.item()
                correct += (pred.argmax(1) == y).type(torch.float).sum().item()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            average_train_loss = train_loss / num_batches
            accuracy = correct / size
            return accuracy, average_train_loss

        def eval_epoch_dan(data_loader, model, loss_fn, optimizer):
            size = len(data_loader.dataset)
            num_batches = len(data_loader)
            model.eval()
            eval_loss = 0
            correct = 0
            for batch, (X, y) in enumerate(data_loader):
                pred = model(X)
                loss = loss_fn(pred, y)
                eval_loss += loss.item()
                correct += (pred.argmax(1) == y).type(torch.float).sum().item()
            average_eval_loss = eval_loss / num_batches
            accuracy = correct / size
            return accuracy, average_eval_loss

        def experiment_dan(model, train_loader, test_loader):
            loss_fn = nn.NLLLoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
            all_train_accuracy = []
            all_test_accuracy = []
            for epoch in range(100):
                train_accuracy, train_loss = train_epoch_dan(train_loader, model, loss_fn, optimizer)
                all_train_accuracy.append(train_accuracy)
                test_accuracy, test_loss = eval_epoch_dan(test_loader, model, loss_fn, optimizer)
                all_test_accuracy.append(test_accuracy)
                if epoch % 10 == 9:
                    print(f'Epoch #{epoch + 1}: train accuracy {train_accuracy:.3f}, dev accuracy {test_accuracy:.3f}')
            return all_train_accuracy, all_test_accuracy

        print("Training DAN model with 50d embeddings...")
        start_time_50d = time.time()
        word_embeddings_50d = read_word_embeddings("data/glove.6B.50d-relativized.txt")
        train_data_50d = SentimentDatasetDAN("data/train.txt", word_embeddings_50d)
        dev_data_50d = SentimentDatasetDAN("data/dev.txt", word_embeddings_50d, train=False)
        train_loader_50d = DataLoader(train_data_50d, batch_size=16, shuffle=True, collate_fn=collate_fn)
        test_loader_50d = DataLoader(dev_data_50d, batch_size=16, shuffle=False, collate_fn=collate_fn)
        model_50d = DAN(word_embeddings_50d, hidden_size=100, num_layers=2, frozen=True)
        train_accuracy_50d, dev_accuracy_50d = experiment_dan(model_50d, train_loader_50d, test_loader_50d)
        end_time_50d = time.time()
        elapsed_time_50d = end_time_50d - start_time_50d
        print(f"DAN 50d model trained in : {elapsed_time_50d} seconds\n")

        print("Training DAN model with 300d embeddings...")
        start_time_300d = time.time()
        word_embeddings_300d = read_word_embeddings("data/glove.6B.300d-relativized.txt")
        train_data_300d = SentimentDatasetDAN("data/train.txt", word_embeddings_300d)
        dev_data_300d = SentimentDatasetDAN("data/dev.txt", word_embeddings_300d, train=False)
        train_loader_300d = DataLoader(train_data_300d, batch_size=16, shuffle=True, collate_fn=collate_fn)
        test_loader_300d = DataLoader(dev_data_300d, batch_size=16, shuffle=False, collate_fn=collate_fn)
        model_300d = DAN(word_embeddings_300d, hidden_size=100, num_layers=2, frozen=True)
        train_accuracy_300d, dev_accuracy_300d = experiment_dan(model_300d, train_loader_300d, test_loader_300d)
        end_time_300d = time.time()
        elapsed_time_300d = end_time_300d - start_time_300d
        print(f"DAN 300d model trained in : {elapsed_time_300d} seconds\n")

        print("Training DAN model with random embeddings...")
        start_time_random = time.time()
        word_embeddings_random = create_random_embeddings(word_embeddings_300d, embedding_dim=300)
        train_data_random = SentimentDatasetDAN("data/train.txt", word_embeddings_random)
        dev_data_random = SentimentDatasetDAN("data/dev.txt", word_embeddings_random, train=False)
        train_loader_random = DataLoader(train_data_random, batch_size=16, shuffle=True, collate_fn=collate_fn)
        test_loader_random = DataLoader(dev_data_random, batch_size=16, shuffle=False, collate_fn=collate_fn)
        model_random = DAN(word_embeddings_random, hidden_size=100, num_layers=2, frozen=False)
        train_accuracy_random, dev_accuracy_random = experiment_dan(model_random, train_loader_random, test_loader_random)
        end_time_random = time.time()
        elapsed_time_random = end_time_random - start_time_random
        print(f"DAN random model trained in : {elapsed_time_random} seconds\n")

        total_time = elapsed_time_50d + elapsed_time_300d + elapsed_time_random
        print(f"Total training time: {total_time} seconds\n")

        plt.figure(figsize=(8, 6))
        plt.plot(train_accuracy_50d, label='DAN 50d')
        plt.plot(train_accuracy_300d, label='DAN 300d')
        plt.plot(train_accuracy_random, label='DAN Random')
        plt.xlabel('Epochs')
        plt.ylabel('Training Accuracy')
        plt.title('Training Accuracy Comparison: DAN 50d vs DAN 300d vs DAN Random')
        plt.legend()
        plt.grid()
        training_accuracy_file = 'graphs/DANmodel/train_accuracy.png'
        plt.savefig(training_accuracy_file)
        print(f"Training accuracy plot saved as {training_accuracy_file}")

        plt.figure(figsize=(8, 6))
        plt.plot(dev_accuracy_50d, label='DAN 50d')
        plt.plot(dev_accuracy_300d, label='DAN 300d')
        plt.plot(dev_accuracy_random, label='DAN Random')
        plt.xlabel('Epochs')
        plt.ylabel('Dev Accuracy')
        plt.title('Dev Accuracy Comparison: DAN 50d vs DAN 300d vs DAN Random')
        plt.legend()
        plt.grid()
        testing_accuracy_file = 'graphs/DANmodel/dev_accuracy.png'
        plt.savefig(testing_accuracy_file)
        print(f"Dev accuracy plot saved as {testing_accuracy_file}\n\n")

if __name__ == "__main__":
    main()
