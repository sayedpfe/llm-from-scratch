"""
Simple Tokenizer Implementation

This module provides basic tokenization strategies for text processing.
Includes character-level, word-level, and subword tokenization concepts.
"""


class CharacterTokenizer:
    """
    Character-level tokenizer.
    Simple but results in long sequences.
    """
    
    def __init__(self):
        self.char_to_idx = {}
        self.idx_to_char = {}
        self.vocab_size = 0
    
    def build_vocab(self, texts):
        """
        Build vocabulary from texts.
        
        Args:
            texts: List of text strings
        """
        # Collect all unique characters
        chars = set()
        for text in texts:
            chars.update(text)
        
        # Add special tokens
        special_tokens = ['<PAD>', '<UNK>', '<BOS>', '<EOS>']
        all_chars = special_tokens + sorted(list(chars))
        
        # Create mappings
        self.char_to_idx = {char: idx for idx, char in enumerate(all_chars)}
        self.idx_to_char = {idx: char for char, idx in self.char_to_idx.items()}
        self.vocab_size = len(all_chars)
        
        print(f"Vocabulary size: {self.vocab_size}")
    
    def encode(self, text):
        """
        Convert text to list of token indices.
        
        Args:
            text: Input text string
        
        Returns:
            List of integer indices
        """
        return [self.char_to_idx.get(char, self.char_to_idx['<UNK>']) 
                for char in text]
    
    def decode(self, indices):
        """
        Convert indices back to text.
        
        Args:
            indices: List of integer indices
        
        Returns:
            Decoded text string
        """
        return ''.join([self.idx_to_char.get(idx, '<UNK>') for idx in indices])


class WordTokenizer:
    """
    Word-level tokenizer.
    Better than character-level but large vocabulary.
    """
    
    def __init__(self):
        self.word_to_idx = {}
        self.idx_to_word = {}
        self.vocab_size = 0
    
    def build_vocab(self, texts, min_freq=1):
        """
        Build vocabulary from texts.
        
        Args:
            texts: List of text strings
            min_freq: Minimum frequency for a word to be included
        """
        from collections import Counter
        
        # Count word frequencies
        word_counts = Counter()
        for text in texts:
            words = text.lower().split()
            word_counts.update(words)
        
        # Filter by frequency
        words = [word for word, count in word_counts.items() 
                if count >= min_freq]
        
        # Add special tokens
        special_tokens = ['<PAD>', '<UNK>', '<BOS>', '<EOS>']
        all_words = special_tokens + sorted(words)
        
        # Create mappings
        self.word_to_idx = {word: idx for idx, word in enumerate(all_words)}
        self.idx_to_word = {idx: word for word, idx in self.word_to_idx.items()}
        self.vocab_size = len(all_words)
        
        print(f"Vocabulary size: {self.vocab_size}")
    
    def encode(self, text):
        """
        Convert text to list of token indices.
        
        Args:
            text: Input text string
        
        Returns:
            List of integer indices
        """
        words = text.lower().split()
        return [self.word_to_idx.get(word, self.word_to_idx['<UNK>']) 
                for word in words]
    
    def decode(self, indices):
        """
        Convert indices back to text.
        
        Args:
            indices: List of integer indices
        
        Returns:
            Decoded text string
        """
        words = [self.idx_to_word.get(idx, '<UNK>') for idx in indices]
        return ' '.join(words)


class SimpleSubwordTokenizer:
    """
    Simple Byte-Pair Encoding (BPE) style tokenizer.
    Balances vocabulary size and sequence length.
    
    Note: This is a simplified implementation for learning purposes.
    Production systems use more sophisticated tokenizers like tiktoken or SentencePiece.
    """
    
    def __init__(self, vocab_size=1000):
        self.vocab_size = vocab_size
        self.token_to_idx = {}
        self.idx_to_token = {}
        self.merges = {}
    
    def get_stats(self, words):
        """
        Count frequency of adjacent character pairs.
        
        Args:
            words: Dictionary of word -> frequency
        
        Returns:
            Dictionary of pair -> frequency
        """
        pairs = {}
        for word, freq in words.items():
            symbols = word.split()
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                pairs[pair] = pairs.get(pair, 0) + freq
        return pairs
    
    def merge_vocab(self, pair, words):
        """
        Merge the most frequent pair in vocabulary.
        
        Args:
            pair: Tuple of (token1, token2) to merge
            words: Current vocabulary
        
        Returns:
            Updated vocabulary
        """
        new_words = {}
        bigram = ' '.join(pair)
        replacement = ''.join(pair)
        
        for word in words:
            new_word = word.replace(bigram, replacement)
            new_words[new_word] = words[word]
        
        return new_words
    
    def build_vocab(self, texts, num_merges=100):
        """
        Build subword vocabulary using BPE.
        
        Args:
            texts: List of text strings
            num_merges: Number of merge operations
        """
        from collections import Counter
        
        # Get word frequencies
        word_counts = Counter()
        for text in texts:
            words = text.lower().split()
            word_counts.update(words)
        
        # Initialize vocabulary with characters
        vocab = {}
        for word, freq in word_counts.items():
            # Add spaces between characters
            vocab[' '.join(word) + ' </w>'] = freq
        
        # Perform merges
        print(f"Starting BPE with {num_merges} merges...")
        for i in range(num_merges):
            pairs = self.get_stats(vocab)
            if not pairs:
                break
            
            best_pair = max(pairs, key=pairs.get)
            vocab = self.merge_vocab(best_pair, vocab)
            self.merges[best_pair] = i
            
            if (i + 1) % 20 == 0:
                print(f"Completed {i + 1} merges")
        
        # Extract tokens
        tokens = set()
        for word in vocab.keys():
            tokens.update(word.split())
        
        # Add special tokens
        special_tokens = ['<PAD>', '<UNK>', '<BOS>', '<EOS>']
        all_tokens = special_tokens + sorted(list(tokens))
        
        # Create mappings
        self.token_to_idx = {token: idx for idx, token in enumerate(all_tokens)}
        self.idx_to_token = {idx: token for token, idx in self.token_to_idx.items()}
        
        print(f"Final vocabulary size: {len(all_tokens)}")
    
    def encode_word(self, word):
        """
        Encode a single word using learned merges.
        
        Args:
            word: Word to encode
        
        Returns:
            List of subword tokens
        """
        word = ' '.join(word) + ' </w>'
        
        while True:
            pairs = [(word[i:i+2], i) for i in range(len(word.split()) - 1)]
            if not pairs:
                break
            
            # Find pair with lowest merge index
            pairs_in_merges = [(pair, i) for pair, i in 
                              [((' '.join(word.split()[i:i+2]), i)) 
                               for i in range(len(word.split()) - 1)]
                              if pair in self.merges]
            
            if not pairs_in_merges:
                break
            
            pair, _ = min(pairs_in_merges, key=lambda x: self.merges[x[0]])
            word = word.replace(pair, ''.join(pair.split()))
        
        return word.split()
    
    def encode(self, text):
        """
        Encode text to indices.
        
        Args:
            text: Input text
        
        Returns:
            List of token indices
        """
        words = text.lower().split()
        tokens = []
        for word in words:
            word_tokens = self.encode_word(word)
            tokens.extend(word_tokens)
        
        return [self.token_to_idx.get(token, self.token_to_idx['<UNK>']) 
                for token in tokens]
    
    def decode(self, indices):
        """
        Decode indices to text.
        
        Args:
            indices: List of token indices
        
        Returns:
            Decoded text
        """
        tokens = [self.idx_to_token.get(idx, '<UNK>') for idx in indices]
        text = ''.join(tokens).replace('</w>', ' ').strip()
        return text


# Example usage
if __name__ == "__main__":
    # Sample texts
    texts = [
        "Hello world! This is a test.",
        "Testing the tokenizer implementation.",
        "Hello again, world of NLP!",
    ]
    
    print("=" * 60)
    print("Character-Level Tokenization")
    print("=" * 60)
    char_tokenizer = CharacterTokenizer()
    char_tokenizer.build_vocab(texts)
    
    sample_text = "Hello world!"
    encoded = char_tokenizer.encode(sample_text)
    decoded = char_tokenizer.decode(encoded)
    
    print(f"\nOriginal: {sample_text}")
    print(f"Encoded: {encoded}")
    print(f"Decoded: {decoded}")
    
    print("\n" + "=" * 60)
    print("Word-Level Tokenization")
    print("=" * 60)
    word_tokenizer = WordTokenizer()
    word_tokenizer.build_vocab(texts)
    
    encoded = word_tokenizer.encode(sample_text)
    decoded = word_tokenizer.decode(encoded)
    
    print(f"\nOriginal: {sample_text}")
    print(f"Encoded: {encoded}")
    print(f"Decoded: {decoded}")
    
    print("\n" + "=" * 60)
    print("Subword Tokenization (BPE)")
    print("=" * 60)
    
    # Need more text for BPE
    extended_texts = texts * 10
    subword_tokenizer = SimpleSubwordTokenizer()
    subword_tokenizer.build_vocab(extended_texts, num_merges=50)
    
    encoded = subword_tokenizer.encode(sample_text)
    print(f"\nOriginal: {sample_text}")
    print(f"Encoded: {encoded}")
