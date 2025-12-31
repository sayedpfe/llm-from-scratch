"""
Basic Self-Attention Implementation from Scratch

This module implements the core self-attention mechanism using only NumPy.
Great starting point for understanding how attention works.
"""

import numpy as np


def softmax(x, axis=-1):
    """
    Compute softmax values for array x.
    
    Args:
        x: Input array
        axis: Axis along which softmax is computed
    
    Returns:
        Softmax probabilities
    """
    # Subtract max for numerical stability
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Compute scaled dot-product attention.
    
    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V
    
    Args:
        Q: Query matrix of shape (batch_size, seq_len, d_k)
        K: Key matrix of shape (batch_size, seq_len, d_k)
        V: Value matrix of shape (batch_size, seq_len, d_v)
        mask: Optional mask of shape (batch_size, seq_len, seq_len)
    
    Returns:
        attention_output: Attention output of shape (batch_size, seq_len, d_v)
        attention_weights: Attention weights of shape (batch_size, seq_len, seq_len)
    """
    # Get dimension of keys
    d_k = K.shape[-1]
    
    # Step 1: Calculate attention scores (QK^T)
    # Shape: (batch_size, seq_len, seq_len)
    attention_scores = np.matmul(Q, K.transpose(0, 2, 1))
    
    # Step 2: Scale by sqrt(d_k)
    attention_scores = attention_scores / np.sqrt(d_k)
    
    # Step 3: Apply mask (if provided)
    if mask is not None:
        # Add large negative value to masked positions
        attention_scores = attention_scores + (mask * -1e9)
    
    # Step 4: Apply softmax to get attention weights
    attention_weights = softmax(attention_scores, axis=-1)
    
    # Step 5: Multiply attention weights by values
    # Shape: (batch_size, seq_len, d_v)
    attention_output = np.matmul(attention_weights, V)
    
    return attention_output, attention_weights


class SelfAttention:
    """
    Self-Attention layer that creates Q, K, V from input.
    """
    
    def __init__(self, d_model, seed=42):
        """
        Initialize self-attention layer.
        
        Args:
            d_model: Dimension of the model
            seed: Random seed for reproducibility
        """
        self.d_model = d_model
        np.random.seed(seed)
        
        # Initialize weight matrices for Q, K, V projections
        # In practice, these would be learned during training
        scale = 1 / np.sqrt(d_model)
        self.W_q = np.random.randn(d_model, d_model) * scale
        self.W_k = np.random.randn(d_model, d_model) * scale
        self.W_v = np.random.randn(d_model, d_model) * scale
    
    def forward(self, X, mask=None):
        """
        Forward pass of self-attention.
        
        Args:
            X: Input tensor of shape (batch_size, seq_len, d_model)
            mask: Optional mask tensor
        
        Returns:
            output: Attention output
            attention_weights: Attention weight matrix
        """
        # Project input to Q, K, V
        Q = np.matmul(X, self.W_q)  # (batch_size, seq_len, d_model)
        K = np.matmul(X, self.W_k)  # (batch_size, seq_len, d_model)
        V = np.matmul(X, self.W_v)  # (batch_size, seq_len, d_model)
        
        # Compute attention
        output, attention_weights = scaled_dot_product_attention(Q, K, V, mask)
        
        return output, attention_weights


class MultiHeadAttention:
    """
    Multi-Head Attention layer.
    """
    
    def __init__(self, d_model, num_heads, seed=42):
        """
        Initialize multi-head attention.
        
        Args:
            d_model: Dimension of the model
            num_heads: Number of attention heads
            seed: Random seed
        """
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # Dimension per head
        
        np.random.seed(seed)
        scale = 1 / np.sqrt(d_model)
        
        # Weight matrices for all heads (combined)
        self.W_q = np.random.randn(d_model, d_model) * scale
        self.W_k = np.random.randn(d_model, d_model) * scale
        self.W_v = np.random.randn(d_model, d_model) * scale
        
        # Output projection
        self.W_o = np.random.randn(d_model, d_model) * scale
    
    def split_heads(self, X):
        """
        Split the last dimension into (num_heads, d_k).
        
        Args:
            X: Tensor of shape (batch_size, seq_len, d_model)
        
        Returns:
            Tensor of shape (batch_size, num_heads, seq_len, d_k)
        """
        batch_size, seq_len, d_model = X.shape
        X = X.reshape(batch_size, seq_len, self.num_heads, self.d_k)
        return X.transpose(0, 2, 1, 3)
    
    def combine_heads(self, X):
        """
        Combine heads back to original shape.
        
        Args:
            X: Tensor of shape (batch_size, num_heads, seq_len, d_k)
        
        Returns:
            Tensor of shape (batch_size, seq_len, d_model)
        """
        batch_size, num_heads, seq_len, d_k = X.shape
        X = X.transpose(0, 2, 1, 3)
        return X.reshape(batch_size, seq_len, self.d_model)
    
    def forward(self, X, mask=None):
        """
        Forward pass of multi-head attention.
        
        Args:
            X: Input tensor of shape (batch_size, seq_len, d_model)
            mask: Optional mask tensor
        
        Returns:
            output: Attention output
            attention_weights: Attention weights from all heads
        """
        batch_size = X.shape[0]
        
        # Linear projections
        Q = np.matmul(X, self.W_q)
        K = np.matmul(X, self.W_k)
        V = np.matmul(X, self.W_v)
        
        # Split into multiple heads
        Q = self.split_heads(Q)  # (batch_size, num_heads, seq_len, d_k)
        K = self.split_heads(K)
        V = self.split_heads(V)
        
        # Compute attention for each head
        # Reshape for attention computation
        Q = Q.reshape(batch_size * self.num_heads, -1, self.d_k)
        K = K.reshape(batch_size * self.num_heads, -1, self.d_k)
        V = V.reshape(batch_size * self.num_heads, -1, self.d_k)
        
        # Apply scaled dot-product attention
        attention_output, attention_weights = scaled_dot_product_attention(
            Q, K, V, mask
        )
        
        # Reshape back
        seq_len = attention_output.shape[1]
        attention_output = attention_output.reshape(
            batch_size, self.num_heads, seq_len, self.d_k
        )
        
        # Combine heads
        attention_output = self.combine_heads(attention_output)
        
        # Final linear projection
        output = np.matmul(attention_output, self.W_o)
        
        return output, attention_weights


def create_causal_mask(seq_len):
    """
    Create a causal mask for autoregressive models.
    Prevents attending to future positions.
    
    Args:
        seq_len: Length of sequence
    
    Returns:
        Mask of shape (seq_len, seq_len)
    """
    mask = np.triu(np.ones((seq_len, seq_len)), k=1)
    return mask


# Example usage
if __name__ == "__main__":
    # Simple example
    print("=" * 60)
    print("Self-Attention Example")
    print("=" * 60)
    
    # Create sample input
    batch_size = 2
    seq_len = 4
    d_model = 8
    
    # Random input embeddings
    X = np.random.randn(batch_size, seq_len, d_model)
    print(f"\nInput shape: {X.shape}")
    print(f"(batch_size={batch_size}, seq_len={seq_len}, d_model={d_model})")
    
    # Test self-attention
    print("\n--- Testing Self-Attention ---")
    self_attn = SelfAttention(d_model)
    output, attention_weights = self_attn.forward(X)
    
    print(f"Output shape: {output.shape}")
    print(f"Attention weights shape: {attention_weights.shape}")
    print(f"\nAttention weights for first sample:")
    print(attention_weights[0])
    print(f"Sum of each row (should be ~1.0): {attention_weights[0].sum(axis=1)}")
    
    # Test multi-head attention
    print("\n--- Testing Multi-Head Attention ---")
    num_heads = 4
    multi_head_attn = MultiHeadAttention(d_model, num_heads)
    output, attention_weights = multi_head_attn.forward(X)
    
    print(f"Output shape: {output.shape}")
    print(f"Number of heads: {num_heads}")
    print(f"Dimension per head (d_k): {d_model // num_heads}")
    
    # Test with causal mask
    print("\n--- Testing with Causal Mask ---")
    mask = create_causal_mask(seq_len)
    mask = np.expand_dims(mask, 0)  # Add batch dimension
    print(f"Causal mask:\n{mask[0]}")
    
    output, attention_weights = self_attn.forward(X, mask=mask)
    print(f"\nAttention weights with mask (first sample):")
    print(attention_weights[0])
    print("Notice: Future positions (upper triangle) have ~0 attention")
