# Transformer Architecture

## Overview

The Transformer is the foundational architecture behind modern Large Language Models. Introduced in the 2017 paper "Attention Is All You Need" by Vaswani et al., it revolutionized NLP by replacing recurrent architectures with self-attention mechanisms.

## Key Components

### 1. Self-Attention Mechanism

**Purpose**: Allows the model to weigh the importance of different words in a sequence when processing each word.

**How it works**:
- Each token is converted into three vectors: Query (Q), Key (K), and Value (V)
- Attention scores are calculated: `Attention(Q, K, V) = softmax(QK^T / √d_k)V`
- The output is a weighted sum of values, where weights are determined by query-key similarity

**Key Insight**: Unlike RNNs, attention allows the model to directly access any position in the sequence, making it excellent for capturing long-range dependencies.

### 2. Multi-Head Attention

**Purpose**: Run multiple attention mechanisms in parallel to capture different types of relationships.

**How it works**:
- Instead of single attention, use h parallel attention "heads"
- Each head learns different attention patterns
- Outputs are concatenated and linearly transformed
- Formula: `MultiHead(Q, K, V) = Concat(head_1, ..., head_h)W^O`

**Benefits**:
- Captures multiple types of relationships simultaneously
- Different heads can focus on different aspects (syntax, semantics, etc.)

### 3. Position Encoding

**Purpose**: Inject information about token positions since attention is position-agnostic.

**How it works**:
- Sinusoidal functions: `PE(pos, 2i) = sin(pos / 10000^(2i/d_model))`
- Added to input embeddings before the first layer
- Allows model to understand sequence order

### 4. Feed-Forward Networks

**Purpose**: Process each position independently after attention.

**Structure**:
```
FFN(x) = max(0, xW_1 + b_1)W_2 + b_2
```
- Two linear transformations with ReLU activation
- Same structure at each position, but different parameters across layers

### 5. Layer Normalization & Residual Connections

**Purpose**: Stabilize training and enable deeper networks.

**Structure**:
- Residual connections: `output = LayerNorm(x + Sublayer(x))`
- Applied around each sub-layer (attention and FFN)
- Crucial for training stability

## Architecture Stack

### Encoder
- Stack of N identical layers (typically N=6 or 12)
- Each layer has:
  - Multi-head self-attention
  - Feed-forward network
  - Layer normalization and residual connections

### Decoder (for sequence-to-sequence tasks)
- Stack of N identical layers
- Each layer has:
  - Masked multi-head self-attention (can't look ahead)
  - Multi-head cross-attention (attends to encoder output)
  - Feed-forward network
  - Layer normalization and residual connections

## Modern Variants

### GPT (Decoder-only)
- Only uses decoder blocks
- Trained with next-token prediction
- Used for: Text generation, completion, few-shot learning

### BERT (Encoder-only)
- Only uses encoder blocks
- Trained with masked language modeling
- Used for: Classification, NER, question answering

### T5/BART (Encoder-Decoder)
- Uses both encoder and decoder
- Trained with various denoising tasks
- Used for: Translation, summarization, general seq2seq

## Key Innovations That Make Transformers Powerful

1. **Parallelization**: Unlike RNNs, all positions can be processed simultaneously
2. **Long-range Dependencies**: Direct connections between all positions
3. **Scalability**: Architecture scales well with more data and compute
4. **Transfer Learning**: Pre-trained models can be fine-tuned for specific tasks

## Training Objectives

### Causal Language Modeling (GPT-style)
- Predict next token given previous tokens
- Naturally suited for generation tasks

### Masked Language Modeling (BERT-style)
- Predict masked tokens given context
- Bidirectional context for better understanding

### Sequence-to-Sequence (T5-style)
- Various denoising objectives
- Flexible framework for many tasks

## Mathematical Foundations

### Attention Formula
```
Attention(Q, K, V) = softmax(QK^T / √d_k)V
```
- `Q`: Query matrix (what we're looking for)
- `K`: Key matrix (what's available to match)
- `V`: Value matrix (what we retrieve)
- `√d_k`: Scaling factor to prevent large dot products

### Complexity
- Self-attention: O(n² · d) where n is sequence length, d is dimension
- Feed-forward: O(n · d²)

## Practical Considerations

### Hyperparameters
- `d_model`: Model dimension (e.g., 768, 1024, 4096)
- `n_heads`: Number of attention heads (e.g., 8, 12, 32)
- `n_layers`: Number of transformer blocks (e.g., 6, 12, 24, 96)
- `d_ff`: Feed-forward dimension (typically 4 × d_model)

### Computational Challenges
- Attention is O(n²) in sequence length
- Solutions: Sparse attention, sliding window, hierarchical approaches

## Next Steps for Learning

1. Implement attention mechanism from scratch
2. Build a simple transformer block
3. Train on a small dataset
4. Experiment with different configurations
5. Study modern optimizations (Flash Attention, etc.)

## References

- [Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762)
- [The Illustrated Transformer by Jay Alammar](http://jalammar.github.io/illustrated-transformer/)
- [Annotated Transformer](http://nlp.seas.harvard.edu/annotated-transformer/)
