# Vision Transformer (ViT) From Scratch – MNIST

This project implements a Vision Transformer (ViT) from scratch using PyTorch and trains it on the MNIST dataset.  
The architecture includes Patch Embedding, Multi-Head Self Attention, Transformer Encoder blocks, and an MLP classification head.

---

## 1. MNIST Dataset Information

Dataset: MNIST Handwritten Digits  

- Total training images: 60,000  
- Total test images: 10,000  
- Image size: 28 × 28 (Grayscale)  
- Number of classes: 10 (Digits 0–9)

Each image is divided into non-overlapping patches before being fed into the Transformer.

---

## 2. Vision Transformer Architecture

The implemented Vision Transformer follows the standard ViT pipeline:

### 2.1 Patch Embedding

- Image size: 28 × 28  
- Patch size: 7 × 7  
- Number of patches: (28 / 7)² = 16  
- Embedding dimension: 64  

Patch embedding is implemented using a Conv2D layer:
- Kernel size = Patch size
- Stride = Patch size

The output patches are flattened and projected into embedding vectors.

---

### 2.2 CLS Token

A learnable `[CLS]` token is added to the patch sequence.
This token aggregates global information and is used for final classification.

---

### 2.3 Positional Encoding

A learnable positional embedding is added to retain spatial information:
- Shape: (1, 1 + num_patches, embedding_dim)

---

### 2.4 Transformer Encoder Blocks

Each Transformer block consists of:

1. Layer Normalization
2. Multi-Head Self Attention
3. Residual Connection
4. Layer Normalization
5. MLP (Feed Forward Network)
6. Residual Connection

Details:
- Number of Transformer blocks: 4
- Attention heads: 4
- MLP hidden dimension: 128
- Activation function: GELU

---

### 2.5 Classification Head

The final output of the CLS token is passed through:
- LayerNorm
- Linear layer → 10 classes

---

## 3. Hyperparameters Used

| Hyperparameter | Value |
|---------------|-------|
| Batch Size | 64 |
| Learning Rate | 0.001 |
| Epochs | 5 |
| Embedding Dimension | 64 |
| Patch Size | 7 |
| Number of Patches | 16 |
| Attention Heads | 4 |
| Transformer Blocks | 4 |
| MLP Hidden Nodes | 128 |
| Optimizer | Adam |
| Loss Function | CrossEntropyLoss |

---

## 4. Training Pipeline

The training loop includes:

- Forward pass
- Cross entropy loss
- Backpropagation
- Optimizer step
- Validation evaluation
- Early stopping (patience = 3)
- Best model checkpoint saving
- TensorBoard logging
- Confusion matrix generation
- Training & validation accuracy plots

---

## 5. Results

After training:

- Best validation accuracy: (Fill after training)
- Confusion matrix saved in `results/`
- Accuracy and loss plots saved in `results/`
- Best model saved in `checkpoints/`
- TensorBoard logs saved in `runs/`

---

## 6. Model Parameter Count

Total trainable parameters: (Printed during training)

---

## 7. How to Run

Install dependencies:

pip install -r requirements.txt

Run training:

python train.py

Run TensorBoard:

tensorboard --logdir=runs

---

## 8. Project Structure

vision-transformer-from-scratch/

├── config.py  
├── dataset.py  
├── model.py  
├── train.py  
├── utils.py  
├── checkpoints/  
├── results/  
└── README.md  

---

## 9. Key Learnings

- Implementation of Vision Transformer from scratch  
- Understanding patch embedding mechanism  
- Working with multi-head self attention  
- Transformer residual architecture  
- Model evaluation and training logging  
- Early stopping and checkpointing  

---

## 10. Future Improvements

- Implement multi-head attention manually (without nn.MultiheadAttention)
- Upgrade to CIFAR-10
- Add data augmentation
- Visualize attention maps
- Experiment with deeper models