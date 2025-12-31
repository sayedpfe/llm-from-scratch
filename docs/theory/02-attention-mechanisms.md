# Attention Mechanisms Deep Dive

## What is Attention?

Attention is a mechanism that allows a model to focus on specific parts of the input when producing each part of the output. It answers the question: "Which parts of the input are most relevant right now?"

## Types of Attention

### 1. Self-Attention (Intra-Attention)

**Definition**: Attention within a single sequence, allowing each position to attend to all positions in the same sequence.

**Use Case**: Understanding relationships between words in a sentence.

**Example**: In "The animal didn't cross the street because it was too tired"
- The word "it" should attend strongly to "animal"
- This helps the model understand what "it" refers to

### 2. Cross-Attention (Encoder-Decoder Attention)

**Definition**: Attention from one sequence to another sequence.

**Use Case**: Machine translation, where decoder attends to encoder outputs.

**Example**: Translating "Hello world" to "Bonjour monde"
- When generating "monde", attend to "world"

### 3. Masked Self-Attention

**Definition**: Self-attention where future positions are masked (can't be attended to).

**Use Case**: Autoregressive models (GPT) where we can't look ahead.

## The Mathematics Behind Attention

### Basic Attention Formula

```
Attention(Q, K, V) = softmax(QK^T / √d_k)V
```

### Step-by-Step Breakdown

#### Step 1: Create Q, K, V Matrices

Starting with input embeddings `X`:
- `Q = XW_Q` (Query: what am I looking for?)
- `K = XW_K` (Key: what do I offer?)
- `V = XW_V` (Value: what do I actually send?)

Where `W_Q`, `W_K`, `W_V` are learned weight matrices.

#### Step 2: Calculate Attention Scores

```
scores = QK^T
```

- Dot product measures similarity between queries and keys
- Higher score = more relevant connection

#### Step 3: Scale the Scores

```
scaled_scores = scores / √d_k
```

- Prevents dot products from becoming too large
- Keeps gradients stable
- `d_k` is the dimension of key vectors

#### Step 4: Apply Softmax

```
attention_weights = softmax(scaled_scores)
```

- Converts scores to probabilities (sum to 1)
- Determines how much to focus on each position

#### Step 5: Weight the Values

```
output = attention_weights × V
```

- Multiply weights by value vectors
- Get weighted combination of all values

## Visual Example

Consider input: "The cat sat on mat"

```
       The   cat   sat   on   mat
The  [0.1  0.05  0.1  0.05  0.7]  <- attention weights for "The"
cat  [0.2  0.5   0.1  0.1   0.1]  <- attention weights for "cat"
sat  [0.1  0.2   0.4  0.2   0.1]  <- attention weights for "sat"
...
```

Each row shows where that word "attends to" in the sequence.

## Multi-Head Attention

### Why Multiple Heads?

Different heads can capture different types of relationships:
- **Head 1**: Syntactic relationships (subject-verb)
- **Head 2**: Semantic relationships (similar meanings)
- **Head 3**: Long-range dependencies
- **Head 4**: Local context

### Implementation

```python
# Conceptual code
MultiHeadAttention(X):
    for each head h in 1..H:
        Q_h = X @ W_Q_h
        K_h = X @ W_K_h
        V_h = X @ W_V_h
        head_h = Attention(Q_h, K_h, V_h)
    
    concatenated = Concat(head_1, ..., head_H)
    output = concatenated @ W_O
    return output
```

### Dimensions

For model dimension `d_model` and `h` heads:
- Each head operates in dimension `d_k = d_model / h`
- All heads together restore original dimension
- Output projection `W_O` mixes information from all heads

## Attention Patterns in Practice

### Local Attention
- Nearby tokens attend to each other
- Important for syntax and grammar

### Global Attention
- Some tokens (like [CLS]) attend to everything
- Aggregates information from entire sequence

### Sparse Attention
- Only attend to specific positions
- Reduces O(n²) complexity
- Used in: Longformer, BigBird

## Attention Variants

### 1. Scaled Dot-Product Attention (Standard)
```
Attention(Q, K, V) = softmax(QK^T / √d_k)V
```
- Most common
- Used in original Transformer

### 2. Additive Attention (Bahdanau)
```
score(q, k) = v^T tanh(W_1q + W_2k)
```
- Earlier approach
- More parameters
- Less efficient than dot-product

### 3. Multiplicative Attention (Luong)
```
score(q, k) = q^T k
```
- Similar to scaled dot-product without scaling
- Simple and effective

### 4. Flash Attention
- Memory-efficient attention
- Recomputes values instead of storing intermediate results
- 2-4x faster for long sequences

### 5. Linear Attention
- Approximates attention with linear complexity
- Trades accuracy for speed
- O(n) instead of O(n²)

## Key Hyperparameters

### d_model (Model Dimension)
- Total dimension of model
- Common values: 512, 768, 1024, 4096
- Larger = more capacity, more compute

### n_heads (Number of Heads)
- How many attention heads to use
- Common values: 8, 12, 16, 32
- More heads = more diverse patterns

### d_k (Key/Query Dimension per Head)
- `d_k = d_model / n_heads`
- Typically 64 or 128

### d_v (Value Dimension per Head)
- Usually equal to d_k
- `d_v = d_model / n_heads`

## Common Issues and Solutions

### Problem 1: Attention Collapse
- All positions attend uniformly
- **Solution**: Proper initialization, learning rate tuning

### Problem 2: Memory Overflow
- O(n²) memory for long sequences
- **Solutions**: Gradient checkpointing, sparse attention, sliding window

### Problem 3: Over-smoothing
- Representations become too similar across layers
- **Solutions**: Layer normalization, residual connections

## Attention Visualization

Understanding what the model learned:
- **Attention maps**: Visualize weight matrices
- **Head specialization**: Different heads learn different patterns
- **Layer depth**: Earlier layers capture syntax, later layers capture semantics

## Attention in Different Architectures

### GPT (Causal/Masked Attention)
- Can only attend to previous positions
- Mask prevents looking ahead
- Perfect for text generation

### BERT (Bidirectional Attention)
- Can attend to all positions
- Better understanding
- Not suitable for generation

### Encoder-Decoder (Cross-Attention)
- Decoder attends to encoder
- Useful for translation, summarization

## Implementation Considerations

### Numerical Stability
- Scaling by √d_k prevents exploding gradients
- Softmax can overflow - use stabilized version

### Efficiency
- Matrix multiplication is parallelizable
- Batch operations for GPU efficiency
- Cache keys and values during inference

### Dropout
- Apply dropout to attention weights
- Prevents overfitting
- Typical rate: 0.1

## Modern Optimizations

### 1. Sparse Attention Patterns
- Only attend to subset of positions
- Reduces O(n²) to O(n√n) or O(n log n)

### 2. Sliding Window Attention
- Attend to fixed window of nearby tokens
- Used in: GPT-Neo, Longformer

### 3. Linear Attention Approximations
- Kernel methods to approximate attention
- O(n) complexity
- Slightly lower quality

### 4. Flash Attention
- Recompute attention to save memory
- Faster training on long sequences

## Practice Exercises

1. **Implement basic attention** from scratch in NumPy
2. **Calculate attention** manually for a 3-word sentence
3. **Visualize attention weights** for a trained model
4. **Experiment with heads**: Train models with different numbers of heads
5. **Compare architectures**: Implement masked vs. bidirectional attention

## References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473)
- [Flash Attention](https://arxiv.org/abs/2205.14135)
- [Efficient Transformers: A Survey](https://arxiv.org/abs/2009.06732)
