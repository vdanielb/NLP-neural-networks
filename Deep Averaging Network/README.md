# Deep Averaging Network (DAN) Model

## How to run
Run ``python main.py --model DAN`` to train DAN models with the 50d and 300d embeddings. The accuracy report will be generated and stored in /graphs/DANmodel

## Model Architecture

### Architecture Details
I implemented a simple DAN model as taught in lecture:
1. Each word in a sentence is mapped to its corresponding embedding vector
2. All word embeddings in a sentence are averaged to create a single sentence representation
3. The averaged embedding is passed through the classifier network

I only used 2 layers: a hidden layer with ReLU activation, and 1 output layer using logits for binary classification. The hidden layer size is 100 units. I also used both the 50d and 300d GloVe embeddings. No dropout layers were used since model performance in the dev (validation) set was already good enough without it.

I ended up not experimenting all that much with different layer numbers and sizes since the 300d model performed well above 77% accuracy.

#### Nonlinearity
- **Activation function**: ReLU (Rectified Linear Unit)
- Applied after the hidden layer, before the output layer
As discussed in lecture, nonlinearity is important to learn non-linear complex relationships in the data. 

### Training Configuration
I used Adam as the optimizer with a learning rate of 0.0001 (I looked it up and this seemed to be the recommended). For the loss function I used Negative Log Likelihood Loss (NLLLoss).

I used a batch size of 16 with 100 epochs. A custom collate function is used to properly batch variable-length sequences without padding. I kept the pretrained embeddings fixed during training (frozen=True)

## Results

### Training and Development Accuracy Comparison

The following graphs compare the performance of DAN models using 50-dimensional and 300-dimensional GloVe embeddings:

#### Training Accuracy
![Training Accuracy Comparison](graphs/DANmodel/train_accuracy.png)

#### Development Accuracy
![Development Accuracy Comparison](graphs/DANmodel/dev_accuracy.png)

### Discussion
On the model using 50-dimensional embeddings, there is a lower dimensional representation (50 features per word). This made training slightly faster, but it is less accurate than the one with 300 features per word.

Meanwhile, the model trained using the 300-dimensional embeddings is more expressive with way more features per word, reaching an accuracy of 0.783 after the 100th epoch.

In both cases, model performance improved rapidly in the first 10 epochs and started to plateau afterwards. While train accuracy steadily improved past the 10th epoch, dev accuracy fluctuated with not much improvement after the 10th epoch for the 300d DAN model, while it fluctuated with slight improvement on the 50d DAN model.

Random embeddings actually performed better at the start. This can be explained by either getting “lucky” with the embeddings or the fact that the random embeddings themselves can be trained while the GloVe embeddings were set to Frozen=True. 

However, the random embedding model overfit: it converged to training accuracy (1.000) after ~20 epochs but with lower dev accuracy that declines over time. With way more trainable parameters (since the random embeddings were trained as well), the model overfits and generalizes poorly. In comparison, the frozen GloVe embeddings show stable convergence and better dev accuracy, showing that pretrained knowledge improves generalization.
