# 🧠 Complete AI/ML Deep Learning Master Guide

### RNN → LSTM → Attention → Transformers → BERT → Encoders → Decoders → CNNs

---

> **Who is this for?** Beginners to advanced learners who want a single, structured, practical guide covering the most important deep learning architectures used in industry today.

---

## 📚 Table of Contents

1. [Recurrent Neural Networks (RNN)](#1-recurrent-neural-networks-rnn)
2. [Long Short-Term Memory (LSTM)](#2-long-short-term-memory-lstm)
3. [Attention Mechanism](#3-attention-mechanism)
4. [Transformer Architecture](#4-transformer-architecture)
5. [Encoder Models](#5-encoder-models)
6. [Decoder Models](#6-decoder-models)
7. [BERT Models](#7-bert-models)
8. [Convolutional Neural Networks (CNN)](#8-convolutional-neural-networks-cnn)
9. [Final Comparison Tables](#9-final-comparison-tables)
10. [Revision Checklist](#10-revision-checklist)

---

# 1. Recurrent Neural Networks (RNN)

## 1.1 Concept & Definition

### 🟢 Beginner Explanation

Imagine you're reading a sentence word by word. When you read the word _"bank"_, you need context from previous words — _"river bank"_ vs _"savings bank"_ — to understand the meaning. A regular neural network (feedforward) processes each input independently with no memory of what came before.

An **RNN (Recurrent Neural Network)** is a neural network that has a **memory** — it passes information from one step to the next, making it ideal for sequential data.

### 🔵 Deeper Explanation

An RNN processes sequences by maintaining a **hidden state** `h_t` — a vector that carries information from previous time steps. At each time step `t`:

- It takes the current input `x_t`
- Combined with the previous hidden state `h_{t-1}`
- Produces a new hidden state `h_t`
- And optionally an output `y_t`

```
h_t = tanh(W_hh * h_{t-1} + W_xh * x_t + b_h)
y_t = W_hy * h_t + b_y
```

### Analogy 🎯

> Think of an RNN like reading a book. You don't forget what happened in Chapter 1 when you're in Chapter 5. The hidden state is your "mental notes" that you carry forward as you read.

---

## 1.2 Why It Exists

### Problem RNN Solves

Traditional feedforward neural networks:

- Have **fixed-size inputs/outputs** — can't handle variable-length sequences
- Have **no temporal memory** — each input is processed independently
- Can't capture **sequential dependencies** (what came before affects what comes next)

### Where it applies:

- Text: "The cat sat on the ..." → predict next word
- Time series: yesterday's stock price influences today's
- Speech: audio is a sequence of frames

---

## 1.3 How It Works (Deep Dive)

### Architecture Breakdown

```
Input Sequence:  x_1   x_2   x_3   x_4
                  |     |     |     |
                 [RNN]→[RNN]→[RNN]→[RNN]
                  |     |     |     |
Output:          y_1   y_2   y_3   y_4

Each [RNN] cell shares the SAME weights W_hh, W_xh
```

### Step-by-Step Data Flow

**Step 1: Initialize hidden state**

```
h_0 = zeros(hidden_size)   # start with empty memory
```

**Step 2: Process each time step**

```
For t = 1 to T:
    h_t = tanh(W_xh * x_t + W_hh * h_{t-1} + b)
    y_t = W_hy * h_t
```

**Step 3: Use final state or all states**

- For **classification** (sentiment): use final `h_T`
- For **sequence-to-sequence** (translation): use all `y_t`

### Key Concept: Weight Sharing

All time steps use the **exact same weight matrices**. This is called **parameter sharing** and lets the network handle variable-length sequences without growing in size.

---

## 1.4 Types of RNN

```
ONE-TO-ONE    : Standard NN (image → label)
ONE-TO-MANY   : Image → Caption
MANY-TO-ONE   : Sentence → Sentiment
MANY-TO-MANY  : Translation (encoder-decoder)
MANY-TO-MANY  : POS Tagging (same length in/out)
```

---

## 1.5 Practical Use Cases

| Use Case             | Industry         | Description                           |
| -------------------- | ---------------- | ------------------------------------- |
| Sentiment Analysis   | E-commerce       | Classify reviews as positive/negative |
| Language Modeling    | NLP              | Predict next word in a sentence       |
| Speech Recognition   | Voice Assistants | Audio → Text                          |
| Time Series Forecast | Finance          | Stock price prediction                |
| Music Generation     | Entertainment    | Generate musical sequences            |

---

## 1.6 Code Example (PyTorch)

```python
import torch
import torch.nn as nn

# Define a simple RNN
class SimpleRNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleRNN, self).__init__()
        # RNN layer: processes sequential input
        self.rnn = nn.RNN(
            input_size=input_size,    # size of each input token embedding
            hidden_size=hidden_size,  # size of hidden state vector
            batch_first=True          # input shape: (batch, seq_len, features)
        )
        # Final linear layer to produce output
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_size)
        out, h_n = self.rnn(x)
        # out shape: (batch_size, seq_len, hidden_size) — all time steps
        # h_n shape: (1, batch_size, hidden_size) — final hidden state only

        # Use only the LAST time step output for classification
        last_output = out[:, -1, :]       # shape: (batch_size, hidden_size)
        result = self.fc(last_output)     # shape: (batch_size, output_size)
        return result

# Test the model
model = SimpleRNN(input_size=10, hidden_size=32, output_size=2)
x = torch.randn(4, 5, 10)  # batch=4, seq_len=5, features=10
output = model(x)
print(output.shape)  # torch.Size([4, 2])
```

---

## 1.7 Advantages & Disadvantages

### ✅ Advantages

- Can handle **variable-length sequences**
- **Parameter sharing** — same weights reused at each step (efficient)
- Works well for **short sequences**

### ❌ Disadvantages

- **Vanishing gradient problem**: Gradients shrink as they backpropagate through many time steps → the network "forgets" distant past events
- **Exploding gradient problem**: Gradients grow uncontrollably (solved with gradient clipping)
- **Sequential computation**: Can't be parallelized — slow to train on long sequences
- **Short-term memory**: Practically forgets information beyond ~10-20 steps

---

## 1.8 The Vanishing Gradient Problem

```
Forward pass:  x1 → x2 → x3 → ... → x100
Backward pass: ∂L/∂x1 = ∂L/∂x100 × ∂x100/∂x99 × ... × ∂x2/∂x1

If each term < 1: 0.9^100 ≈ 0.0000265  (vanishes!)
If each term > 1: 1.1^100 ≈ 13780     (explodes!)
```

This is the fundamental limitation that led to **LSTM**.

---

## 1.9 Common Mistakes

| Mistake                                          | Correction                                                      |
| ------------------------------------------------ | --------------------------------------------------------------- |
| Not setting `batch_first=True`                   | Default is (seq, batch, features) — set batch_first for clarity |
| Using RNN for long sequences                     | Use LSTM or Transformer instead                                 |
| Forgetting to reset hidden state between batches | Always pass `h_0=None` or explicitly reset                      |
| Using raw text instead of embeddings             | Convert tokens to embeddings first                              |

---

## 1.10 Interview Questions — RNN

**Q1: What is the vanishing gradient problem in RNNs?**

> As gradients are backpropagated through many time steps (BPTT), they get multiplied by weights repeatedly. If weights < 1, gradients shrink exponentially to near zero. This means early time steps receive almost no gradient signal, so the network can't learn long-range dependencies. Solution: LSTM/GRU with gating mechanisms, or Transformers with attention.

**Q2: What is BPTT (Backpropagation Through Time)?**

> BPTT is the algorithm for training RNNs. We unroll the RNN across all time steps, then apply standard backpropagation through this unrolled graph. Truncated BPTT limits the number of unroll steps to reduce memory and computation.

**Q3: Why do RNNs share weights across time steps?**

> Weight sharing allows the network to handle variable-length sequences. The same "rules" for processing text at position 1 should apply at position 100. It also dramatically reduces the number of parameters.

**Q4: What are the types of RNN architectures?**

> One-to-one (standard NN), one-to-many (image captioning), many-to-one (sentiment), many-to-many same length (POS tagging), many-to-many different length (translation via encoder-decoder).

**Q5: Scenario — Your RNN model trains well on short sequences but fails on long sequences. What do you do?**

> Switch to LSTM or GRU to handle long-range dependencies. Use gradient clipping to prevent exploding gradients. Apply truncated BPTT. Consider Transformer models for very long sequences.

---

## 1.11 Summary

> ✅ **RNN = Neural network with memory via hidden state**
> ✅ **Great for short sequences, terrible for long ones**
> ✅ **Vanishing gradient → Led to invention of LSTM**
> ✅ **Sequential processing → Led to invention of Transformers**

---

---

# 2. Long Short-Term Memory (LSTM)

## 2.1 Concept & Definition

### 🟢 Beginner Explanation

The problem with RNN is it forgets things quickly — like someone with short-term memory loss. LSTM was designed to be like a person with a **notebook**: they can decide what to write down, what to erase, and what to recall when needed.

LSTM stands for **Long Short-Term Memory**. It was introduced by Hochreiter & Schmidhuber in **1997** specifically to solve the vanishing gradient problem in RNNs.

### 🔵 Deeper Explanation

LSTM introduces a **cell state** `C_t` — a separate "conveyor belt" of memory that runs parallel to the hidden state. Information can be added or removed from the cell state via carefully regulated **gates**. These gates are small neural networks that output values between 0 and 1, deciding how much information to let through.

---

## 2.2 Why It Exists

### Problem LSTM Solves

- Standard RNNs fail on long-range dependencies
- Vanishing gradient makes it impossible to learn "the subject 50 words ago determines the verb conjugation now"
- LSTM's gating mechanism preserves gradients over long sequences

---

## 2.3 How It Works (Deep Dive)

### The LSTM Cell — 4 Components

```
         ┌───────────────────────────────────────────┐
         │                LSTM Cell                   │
  h_{t-1}│    ┌────┐    ┌────┐    ┌────┐    ┌────┐  │ h_t
─────────┼───►│ f  │    │ i  │    │ g  │    │ o  │──┼───►
         │    │gate│    │gate│    │gate│    │gate│  │
  x_t    │    └────┘    └────┘    └────┘    └────┘  │
─────────┼───────────────────────────────────────────┘
         │
  C_{t-1}│══════════════════════════════════════►C_t
         └───────────────────────────────────────────┘
```

### The 3 Gates Explained

**1. Forget Gate (f_t) — "What to erase from memory"**

```
f_t = σ(W_f · [h_{t-1}, x_t] + b_f)
```

- Sigmoid output: 0 = completely forget, 1 = completely keep
- Decides what part of cell state `C_{t-1}` to discard
- Example: When reading "He was born in France. He moved to Germany. He speaks...", forget the subject's location.

**2. Input Gate (i_t) — "What new info to write to memory"**

```
i_t = σ(W_i · [h_{t-1}, x_t] + b_i)    # How much to write
g_t = tanh(W_g · [h_{t-1}, x_t] + b_g)  # What to write
```

- `i_t` controls the magnitude (0 to 1)
- `g_t` is the actual candidate values (-1 to 1)

**3. Cell State Update — "Combining forget and input"**

```
C_t = f_t ⊙ C_{t-1} + i_t ⊙ g_t
      ───────────────   ──────────
      (old memory       (new memory
       scaled by         to add)
       forget gate)
```

**4. Output Gate (o_t) — "What to output now"**

```
o_t = σ(W_o · [h_{t-1}, x_t] + b_o)
h_t = o_t ⊙ tanh(C_t)
```

- Controls what part of cell state to expose as output `h_t`

### Why This Solves Vanishing Gradient

The cell state update is:

```
C_t = f_t ⊙ C_{t-1} + i_t ⊙ g_t
```

The gradient `∂C_t/∂C_{t-1} = f_t` — just a scalar multiply. No activation function squashing! Gradients can flow unchanged (if f_t ≈ 1) over many time steps.

### Analogy 🎯

> Think of LSTM as a student with a whiteboard:
>
> - **Forget gate**: Eraser — decides what to wipe off
> - **Input gate**: Marker — decides what to write
> - **Cell state**: The whiteboard — long-term memory
> - **Output gate**: The student's answer — what they say based on the whiteboard

---

## 2.4 GRU — Simplified LSTM

**Gated Recurrent Unit (GRU)** (Cho et al., 2014) is a simplified LSTM with only 2 gates:

- **Reset gate**: How much to forget the past
- **Update gate**: How much to update the hidden state

```
GRU vs LSTM:
- GRU: 2 gates, no separate cell state, fewer parameters
- LSTM: 3 gates + cell state, more expressive
- GRU: Faster to train, similar performance on many tasks
```

---

## 2.5 Bidirectional LSTM

Standard LSTM only looks backward (past context). **BiLSTM** runs two LSTMs:

- One forward (left → right)
- One backward (right → left)

```
    ┌──────────────────────────────────┐
    │ → → → → → → Forward LSTM → → → │
x1 x2 x3 x4 x5
    │ ← ← ← ← ← Backward LSTM ← ← ← │
    └──────────────────────────────────┘
          Concatenate at each step
```

Used in: Named Entity Recognition, POS tagging (tasks needing full context)

---

## 2.6 Stacked LSTM

Multiple LSTM layers stacked:

```
Layer 3: LSTM ──────────────────────► output
           ↑
Layer 2: LSTM ──────────────────────►
           ↑
Layer 1: LSTM ──────────────────────►
           ↑
Input:    x1  x2  x3  x4  x5
```

Each layer learns higher-level representations. More powerful but slower to train.

---

## 2.7 Practical Use Cases

| Use Case            | Type             | Why LSTM?                      |
| ------------------- | ---------------- | ------------------------------ |
| Machine Translation | Seq2Seq LSTM     | Long dependencies in sentences |
| Speech Recognition  | BiLSTM           | Context from both sides        |
| Text Generation     | LSTM             | Generate coherent long text    |
| Anomaly Detection   | LSTM Autoencoder | Model normal sequence patterns |
| Sentiment Analysis  | BiLSTM           | Full sentence context needed   |

---

## 2.8 Code Example (PyTorch)

```python
import torch
import torch.nn as nn

class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_size, num_layers, num_classes):
        super(LSTMClassifier, self).__init__()

        # Embedding layer: converts token IDs to dense vectors
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        # LSTM layer with multiple stacked layers
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,    # stack multiple LSTM layers
            batch_first=True,
            bidirectional=True,       # BiLSTM — doubles output size
            dropout=0.3               # dropout between LSTM layers
        )

        # Final classifier: *2 because bidirectional
        self.classifier = nn.Linear(hidden_size * 2, num_classes)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        # x: (batch_size, seq_len) — token IDs
        embedded = self.dropout(self.embedding(x))
        # embedded: (batch_size, seq_len, embed_dim)

        lstm_out, (h_n, c_n) = self.lstm(embedded)
        # lstm_out: (batch_size, seq_len, hidden*2) — all time step outputs
        # h_n: (num_layers*2, batch, hidden) — final hidden states
        # c_n: (num_layers*2, batch, hidden) — final cell states

        # Get last time step output (or use mean pooling)
        last_out = lstm_out[:, -1, :]  # (batch_size, hidden*2)
        output = self.classifier(self.dropout(last_out))
        return output  # (batch_size, num_classes)

# Test
model = LSTMClassifier(vocab_size=5000, embed_dim=128,
                        hidden_size=256, num_layers=2, num_classes=3)
x = torch.randint(0, 5000, (8, 50))  # batch=8, seq_len=50
print(model(x).shape)  # torch.Size([8, 3])
```

---

## 2.9 Advantages & Disadvantages

### ✅ Advantages

- Solves vanishing gradient — handles **long-range dependencies**
- Selective memory — decides what to remember/forget
- Much better than vanilla RNN for NLP tasks
- Bidirectional variant captures both past and future context

### ❌ Disadvantages

- **Still sequential** — cannot be parallelized (slow training)
- **More parameters** than RNN — heavier computation
- **Harder to interpret** — what's in the cell state?
- **Transformers now outperform** LSTM on most tasks with enough data

---

## 2.10 RNN vs LSTM vs GRU Comparison

| Feature         | RNN               | LSTM                  | GRU                     |
| --------------- | ----------------- | --------------------- | ----------------------- |
| Memory type     | Hidden state only | Cell + Hidden state   | Hidden state only       |
| Number of gates | 0                 | 3 (f, i, o)           | 2 (r, u)                |
| Long-range deps | ❌ Poor           | ✅ Good               | ✅ Good                 |
| Parallelizable  | ❌ No             | ❌ No                 | ❌ No                   |
| Parameters      | Low               | High                  | Medium                  |
| Training speed  | Fast              | Slow                  | Medium                  |
| When to use     | Very short seqs   | Long seqs, more power | Long seqs, less compute |

---

## 2.11 Common Mistakes

| Mistake                                | Correction                                                        |
| -------------------------------------- | ----------------------------------------------------------------- |
| Confusing `h_n` and `lstm_out`         | `h_n` is final hidden state; `lstm_out` has all time step outputs |
| Forgetting `batch_first=True`          | Default: (seq, batch, feature) — confusing                        |
| Not handling variable-length sequences | Use `pack_padded_sequence` for efficiency                         |
| Using LSTM when Transformer is better  | For text > 512 tokens with large data, use Transformer            |

---

## 2.12 Interview Questions — LSTM

**Q1: How does LSTM solve the vanishing gradient problem?**

> LSTM introduces a cell state with additive gradient flow. The gradient through the cell state is `∂C_t/∂C_{t-1} = f_t`, a simple multiplication without activation function. If the forget gate stays close to 1, gradients flow unchanged through hundreds of time steps.

**Q2: Explain each gate in LSTM.**

> Forget gate: decides what to erase from cell state using sigmoid. Input gate: decides what new information to add (sigmoid for "how much" + tanh for "what"). Cell state: actual long-term memory, updated by combining forget and input. Output gate: decides what to expose from cell state to hidden state/output.

**Q3: What is the difference between cell state and hidden state?**

> Cell state (`C_t`) is long-term memory — it flows through time with minimal modification (like a "highway"). Hidden state (`h_t`) is short-term memory — it's the LSTM's output at each step and is influenced by the cell state via output gate and tanh. h_t is more processed/filtered.

**Q4: When would you choose GRU over LSTM?**

> GRU when: smaller dataset, less compute budget, speed is critical, or when you need a simpler model. LSTM when: complex long-range dependencies, more data available, or when GRU doesn't achieve enough performance.

**Q5: Scenario — Your LSTM is learning slowly and overfitting. What do you do?**

> Add dropout between LSTM layers (`dropout` parameter). Reduce hidden size. Use a single layer instead of stacked. Try GRU. Use pre-trained embeddings (GloVe, FastText). Consider a Transformer with pretrained weights (BERT).

---

## 2.13 Summary

> ✅ **LSTM = RNN + 3 gates + cell state = long-term memory**
> ✅ **Forget gate erases, Input gate writes, Output gate exposes**
> ✅ **Cell state = gradient highway = solution to vanishing gradient**
> ✅ **BiLSTM captures both past and future context**
> ✅ **GRU = lighter LSTM with 2 gates**
> ✅ **Both replaced by Transformers for most NLP tasks today**

---

---

# 3. Attention Mechanism

## 3.1 Concept & Definition

### 🟢 Beginner Explanation

When translating "The cat sat on the mat" to French, you don't translate each word in isolation. When producing "Le chat", you pay _attention_ to the word "The" and "cat" specifically. When producing "sur", you look at "on". This selective focus is exactly what the **attention mechanism** does.

### 🔵 Deeper Explanation

Attention allows a model to **dynamically focus on different parts of the input** when producing each part of the output. Instead of compressing the entire input into a fixed-size vector (the bottleneck problem in seq2seq), attention lets the decoder look directly at all encoder states and take a weighted combination.

---

## 3.2 Why It Exists

### The Bottleneck Problem in Seq2Seq

```
Encoder:  "The cat sat on the mat"
            ↓ ↓ ↓ ↓ ↓ ↓
         [LSTM]─[LSTM]─[LSTM]─[LSTM]─[LSTM]─[LSTM]
                                               ↓
                                    context vector (fixed 256-dim)
                                               ↓
Decoder: [LSTM]─[LSTM]─[LSTM]─[LSTM]─[LSTM]─[LSTM]
          ↓      ↓      ↓      ↓      ↓      ↓
        "Le"  "chat"   "est"  "assis" "sur"  "le"
```

The **entire input** must be compressed into **one fixed vector**. For long sentences, crucial information is lost.

**Attention solution**: Let decoder look at ALL encoder states, not just the final one.

---

## 3.3 How Attention Works — Step by Step

### Bahdanau Attention (Additive Attention, 2015)

**Step 1: Score each encoder state**

```
For each decoder step t, for each encoder position i:
score(s_{t-1}, h_i) = v^T · tanh(W_s · s_{t-1} + W_h · h_i)
```

This score measures how relevant encoder state `h_i` is to current decoder state `s_{t-1}`.

**Step 2: Normalize scores (softmax)**

```
α_{t,i} = softmax(score(s_{t-1}, h_i)) for all i
```

Now `α_{t,i}` are attention weights that sum to 1.

**Step 3: Compute context vector (weighted sum)**

```
c_t = Σ_i α_{t,i} · h_i
```

This context vector is a soft combination of ALL encoder states, weighted by relevance.

**Step 4: Use context to produce output**

```
s_t = LSTM(y_{t-1}, s_{t-1}, c_t)
output_t = softmax(W · [s_t; c_t])
```

### Visualization of Attention Weights

```
Input:    "The   cat   sat   on   the   mat"
           h_1   h_2   h_3   h_4   h_5   h_6

When generating "assis" (sat):
Attention: 0.02  0.05  0.85  0.05  0.02  0.01
           ─────────────────────────────────────
                        ↑ 85% attention on "sat"
```

---

## 3.4 Scaled Dot-Product Attention (used in Transformers)

This is the modern version of attention:

```
Attention(Q, K, V) = softmax(Q·K^T / √d_k) · V
```

- **Q (Query)**: "What am I looking for?" — from the decoder/current position
- **K (Key)**: "What do I have to offer?" — from the encoder/all positions
- **V (Value)**: "The actual content" — from the encoder/all positions

### Intuition with an Analogy 🎯

> Imagine you're in a library (the Key-Value store).
> You have a search query Q ("books about cats").
> Each book has a title/tag (Key) and actual content (Value).
> You compute similarity between your query and all keys.
> The books most similar to your query get higher weights.
> You get a blend of all book contents, weighted by relevance.

### Step by step:

```
1. Q·K^T  → raw similarity scores  (shape: seq_len × seq_len)
2. / √d_k  → scale down to prevent softmax saturation
3. softmax → convert to probability weights
4. × V     → weighted sum of values
```

---

## 3.5 Multi-Head Attention

Instead of one attention computation, do **h parallel attention operations** (heads), then concatenate:

```
MultiHead(Q,K,V) = Concat(head_1, ..., head_h) · W_O

head_i = Attention(Q·W_i^Q, K·W_i^K, V·W_i^V)
```

**Why multiple heads?**

- Head 1 might learn syntactic relationships (subject-verb agreement)
- Head 2 might learn semantic relationships (word meaning similarity)
- Head 3 might learn coreference (which pronoun refers to which noun)
- Different heads capture different types of dependencies

```
"The animal didn't cross the street because it was tired"
     ↑                                     ↑
Head A: "it" → "animal" (coreference)
Head B: "tired" → "animal" (semantic property)
Head C: "cross" → "street" (verb-object)
```

---

## 3.6 Self-Attention

In **self-attention**, Q, K, and V all come from the **same sequence**:

```
Input: "The cat sat"
Each word attends to ALL other words to build context-aware representations

"sat" → looks at ["The", "cat", "sat"] to understand context
```

This is the key innovation in Transformers — every position can directly attend to every other position, unlike RNNs where distant positions must "pass through" intermediate states.

---

## 3.7 Code Example

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Q: (batch, heads, seq_len, d_k)
    K: (batch, heads, seq_len, d_k)
    V: (batch, heads, seq_len, d_v)
    """
    d_k = Q.size(-1)

    # Step 1: Dot product of Q and K^T
    scores = torch.matmul(Q, K.transpose(-2, -1))   # (batch, heads, seq, seq)

    # Step 2: Scale to prevent vanishing gradients in softmax
    scores = scores / math.sqrt(d_k)

    # Step 3: Apply mask (optional — for padding or causal masking)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))

    # Step 4: Softmax → attention weights
    attn_weights = F.softmax(scores, dim=-1)

    # Step 5: Weighted sum of values
    output = torch.matmul(attn_weights, V)  # (batch, heads, seq, d_v)
    return output, attn_weights

# Quick test
batch, heads, seq_len, d_k = 2, 4, 10, 64
Q = torch.randn(batch, heads, seq_len, d_k)
K = torch.randn(batch, heads, seq_len, d_k)
V = torch.randn(batch, heads, seq_len, d_k)
out, weights = scaled_dot_product_attention(Q, K, V)
print(out.shape)      # torch.Size([2, 4, 10, 64])
print(weights.shape)  # torch.Size([2, 4, 10, 10])
```

---

## 3.8 Types of Attention

| Type                  | Q comes from         | K/V comes from | Used in             |
| --------------------- | -------------------- | -------------- | ------------------- |
| Self-attention        | Same sequence        | Same sequence  | Transformer encoder |
| Cross-attention       | Decoder              | Encoder        | Transformer decoder |
| Bahdanau              | Decoder hidden state | Encoder states | Seq2Seq LSTM        |
| Masked self-attention | Same (causal)        | Same (causal)  | GPT decoder         |

---

## 3.9 Interview Questions — Attention

**Q1: What problem does attention solve?**

> It solves the information bottleneck in seq2seq models. Instead of compressing all input information into one fixed vector, attention lets the decoder directly access all encoder states via a weighted combination. It also enables the model to capture long-range dependencies without the sequential limitations of RNNs.

**Q2: Explain Q, K, V in attention.**

> Q (Query) is what you're looking for. K (Key) represents what each position has to offer for matching. V (Value) is the actual content. Attention computes similarity between Q and all K's (via dot product), normalizes with softmax to get weights, then returns a weighted sum of V's.

**Q3: Why divide by √d_k in scaled dot-product attention?**

> For large d_k, dot products grow large in magnitude, pushing softmax into regions with very small gradients (near 0 or 1). Dividing by √d_k keeps the dot products in a reasonable range for stable softmax gradients.

**Q4: What is multi-head attention and why use it?**

> Running h parallel attention computations with different learned projections (W_Q, W_K, W_V per head), then concatenating results. Different heads can learn to attend to different relationship types simultaneously (syntactic, semantic, coreference etc.).

---

## 3.10 Summary

> ✅ **Attention = dynamic, content-based weighting of input**
> ✅ **Solves bottleneck problem of fixed-size context vectors**
> ✅ **Q·K^T/√d_k → softmax → ×V = scaled dot-product attention**
> ✅ **Multi-head = multiple parallel attention computations**
> ✅ **Self-attention = each position attends to all positions in same sequence**

---

---

# 4. Transformer Architecture

## 4.1 Concept & Definition

### 🟢 Beginner Explanation

Before Transformers (2017), the best NLP models used LSTMs + Attention. But LSTMs are slow because they process sequences one step at a time. The **Transformer** says: "What if we use _only_ attention — no recurrence at all?" This allows **full parallelization** and direct connections between all positions.

The paper "**Attention Is All You Need**" (Vaswani et al., 2017) introduced the Transformer and changed AI forever.

### 🔵 Deeper Explanation

A Transformer processes the **entire sequence simultaneously** using self-attention to capture relationships between all positions. It consists of:

- An **Encoder stack**: processes the input
- A **Decoder stack**: generates the output

---

## 4.2 Full Architecture Diagram

```
                    TRANSFORMER ARCHITECTURE
         ┌─────────────────────────────────────────────────┐
         │                                                 │
  Input  │  ENCODER STACK (N=6 layers)                    │
  ───────►│  ┌──────────────────────────────────────────┐  │
         │  │  Multi-Head Self-Attention               │  │
         │  │              ↓                           │  │
         │  │  Add & Layer Norm                        │  │
         │  │              ↓                           │  │
         │  │  Feed-Forward Network                    │  │
         │  │              ↓                           │  │
         │  │  Add & Layer Norm                        │  │
         │  └──────────────────────────────────────────┘  │
         │                ↓ (repeat × 6)                   │
         │           Encoder Output                        │
         │                                                 │
  Output │  DECODER STACK (N=6 layers)                    │
  ◄──────│  ┌──────────────────────────────────────────┐  │
         │  │  Masked Multi-Head Self-Attention        │  │
         │  │              ↓                           │  │
         │  │  Add & Layer Norm                        │  │
         │  │              ↓                           │  │
         │  │  Multi-Head Cross-Attention              │  │
         │  │  (Q←Decoder, K/V←Encoder)                │  │
         │  │              ↓                           │  │
         │  │  Add & Layer Norm                        │  │
         │  │              ↓                           │  │
         │  │  Feed-Forward Network                    │  │
         │  │              ↓                           │  │
         │  │  Add & Layer Norm                        │  │
         │  └──────────────────────────────────────────┘  │
         │                ↓ (repeat × 6)                   │
         │           Linear + Softmax                      │
         └─────────────────────────────────────────────────┘
```

---

## 4.3 Component Deep Dive

### A. Input Embeddings + Positional Encoding

Since Transformers process all tokens simultaneously (no sequential order), they need a way to encode position information.

```
Input Embedding: "cat" → [0.2, -0.5, 0.8, ...] (512-dim)

Positional Encoding:
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

Final: Token Embedding + Positional Encoding
```

The sinusoidal encoding creates a unique pattern for each position that the model can learn to decode. Position 0 and Position 1 have different PE vectors, giving positional context.

### B. Multi-Head Self-Attention

```python
# In the encoder, Q=K=V=X (self-attention)
# In the decoder cross-attention: Q=decoder, K=V=encoder

MultiHead(Q,K,V) = Concat(head_1,...,head_h) · W_O
head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)
```

With 8 heads and d_model=512: each head has d_k = 512/8 = 64.

### C. Feed-Forward Network (FFN)

After attention, each position independently goes through a 2-layer MLP:

```
FFN(x) = max(0, xW_1 + b_1)W_2 + b_2
```

- Inner dimension: 2048 (4× d_model)
- Activation: ReLU (original) or GELU (modern)
- **Same weights for all positions** but applied independently

### D. Add & Layer Norm (Residual Connections)

```
output = LayerNorm(x + Sublayer(x))
```

The residual connection `x + Sublayer(x)` allows gradients to flow directly through the network, enabling very deep models. LayerNorm stabilizes activations during training.

### E. Masking

**Padding mask**: Ignore padded tokens in the input. Set scores to -inf for padding positions before softmax.

**Causal mask** (in decoder self-attention): Prevent attending to future tokens during training (autoregressive generation). Token at position `t` can only attend to positions 0 to t.

```
Causal mask for 5 tokens:
  pos: 0 1 2 3 4
  0: [1 0 0 0 0]   ← position 0 can only see itself
  1: [1 1 0 0 0]   ← position 1 sees 0 and 1
  2: [1 1 1 0 0]   ← position 2 sees 0,1,2
  3: [1 1 1 1 0]
  4: [1 1 1 1 1]
```

---

## 4.4 Encoder vs Decoder

| Feature             | Encoder                    | Decoder                     |
| ------------------- | -------------------------- | --------------------------- |
| Self-attention type | Bidirectional (full)       | Causal (masked)             |
| Cross-attention     | ❌ None                    | ✅ Yes (attends to encoder) |
| Task                | Understand/encode input    | Generate output tokens      |
| Examples            | BERT, RoBERTa              | GPT, LLaMA                  |
| When used alone     | Classification, embeddings | Text generation             |

---

## 4.5 Why Transformers Are So Powerful

**1. Parallelization**: Unlike RNNs, all positions are processed simultaneously → 10-100× faster training

**2. Long-range dependencies**: Any two positions connect directly through attention (O(1) path length vs O(n) for RNN)

**3. Scalability**: Adding more layers, heads, d_model consistently improves performance

**4. Transfer learning**: Pre-train on massive data, fine-tune on specific tasks

```
RNN path length between positions:  O(n) — must pass through all intermediate states
Transformer path length:            O(1) — direct attention connection
```

---

## 4.6 Complexity Analysis

| Model       | Time per layer | Sequential ops | Max path length |
| ----------- | -------------- | -------------- | --------------- |
| RNN         | O(n·d²)        | O(n)           | O(n)            |
| LSTM        | O(n·d²)        | O(n)           | O(n)            |
| Transformer | O(n²·d)        | O(1)           | O(1)            |
| Conv (k)    | O(k·n·d²)      | O(1)           | O(log_k(n))     |

Note: Transformer is quadratic in sequence length n — problematic for very long sequences.

---

## 4.7 Code Example

```python
import torch
import torch.nn as nn
import math

class TransformerBlock(nn.Module):
    """Single Transformer encoder block."""
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        # Multi-head attention
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        # Position-wise feed-forward
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),   # expand: 512 → 2048
            nn.GELU(),                   # GELU activation
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)    # compress: 2048 → 512
        )
        # Layer normalization (applied BEFORE sublayer in modern "pre-norm")
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_key_padding_mask=None):
        # Pre-norm variant (more stable): norm BEFORE sublayer
        # Self-attention with residual connection
        normed = self.norm1(x)
        attn_out, _ = self.attention(normed, normed, normed,
                                      key_padding_mask=src_key_padding_mask)
        x = x + self.dropout(attn_out)  # residual connection

        # FFN with residual connection
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""
    def __init__(self, d_model, max_seq_len=512, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # Create positional encoding matrix once
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float()
                             * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)  # even dims
        pe[:, 1::2] = torch.cos(position * div_term)  # odd dims
        pe = pe.unsqueeze(0)  # (1, max_seq_len, d_model)
        self.register_buffer('pe', pe)  # not a learnable parameter

    def forward(self, x):
        # Add positional encoding to embeddings
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

# Test
block = TransformerBlock(d_model=512, num_heads=8, d_ff=2048)
x = torch.randn(4, 20, 512)  # batch=4, seq_len=20, d_model=512
out = block(x)
print(out.shape)  # torch.Size([4, 20, 512])
```

---

## 4.8 Practical Use Cases

| Use Case            | Architecture    | Example Models           |
| ------------------- | --------------- | ------------------------ |
| Machine Translation | Encoder-Decoder | Original Transformer, T5 |
| Text Classification | Encoder only    | BERT, RoBERTa            |
| Text Generation     | Decoder only    | GPT-2/3/4, LLaMA         |
| Summarization       | Encoder-Decoder | BART, T5                 |
| Question Answering  | Encoder         | BERT fine-tuned          |
| Code Generation     | Decoder         | Codex, CodeLlama         |

---

## 4.9 Positional Encoding Variants

| Type             | Formula           | Used in              | Pros/Cons                              |
| ---------------- | ----------------- | -------------------- | -------------------------------------- |
| Sinusoidal       | sin/cos functions | Original Transformer | Fixed, generalizes to longer sequences |
| Learned Absolute | Embedding lookup  | BERT, GPT-2          | More flexible, fixed max length        |
| RoPE             | Rotary PE         | LLaMA, GPT-NeoX      | Better extrapolation                   |
| ALiBi            | Attention bias    | MPT, BLOOM           | No position params                     |

---

## 4.10 Common Mistakes

| Mistake                         | Correction                                                     |
| ------------------------------- | -------------------------------------------------------------- |
| Not scaling dot product         | Always divide by √d_k                                          |
| Wrong mask shape                | Padding mask: (batch, seq) — not (seq, seq)                    |
| Using post-norm everywhere      | Pre-norm (norm before sublayer) is more stable for deep models |
| Forgetting residual connections | Critical for gradient flow in deep Transformers                |

---

## 4.11 Interview Questions — Transformer

**Q1: Why did Transformers replace RNNs/LSTMs?**

> Three reasons: (1) Full parallelization — all positions processed simultaneously, 10-100× faster training. (2) Better long-range dependencies — O(1) path length between any two positions. (3) Better scalability — performance reliably improves with more data and parameters.

**Q2: What is the role of residual connections in Transformers?**

> Residual connections (`x + Sublayer(x)`) allow gradients to flow directly without modification through the shortcut path. This prevents vanishing gradients in very deep networks (12-96+ layers) and makes training stable.

**Q3: What is Layer Normalization and why use it instead of Batch Normalization?**

> LayerNorm normalizes across the feature dimension (per sample, across all d_model dimensions). BatchNorm normalizes across the batch dimension. LayerNorm is preferred because: it works with variable-length sequences, doesn't depend on batch statistics at inference, and works with batch size = 1.

**Q4: What makes the Transformer quadratic in sequence length?**

> In self-attention, every token attends to every other token. For a sequence of n tokens, we compute an n×n attention matrix. Both memory and computation are O(n²·d). For n=512 this is fine; for n=100,000 this is prohibitive (→ sparse attention variants like Longformer, BigBird).

**Q5: Explain why positional encoding is needed.**

> Transformers process all positions simultaneously with no inherent order. Without positional encoding, "cat sat mat" and "mat sat cat" would produce identical outputs (the attention operation is permutation-equivariant). PE adds position information so the model can distinguish position 1 from position 5.

---

## 4.12 Summary

> ✅ **Transformer = Self-Attention + FFN + Residuals + LayerNorm, stacked N times**
> ✅ **Encoder: bidirectional self-attention → understands input**
> ✅ **Decoder: causal self-attention + cross-attention → generates output**
> ✅ **Positional encoding gives order information**
> ✅ **Multi-head = parallel attention for different relationship types**
> ✅ **Fully parallelizable → fast training → scales to billions of parameters**

---

---

# 5. Encoder Models

## 5.1 Concept & Definition

### 🟢 Beginner Explanation

An encoder model is the "understanding" half of the Transformer. It reads the entire input and produces rich, contextualized representations of each token. Think of it as a **reader who fully reads a document and produces a detailed understanding**.

### 🔵 Deeper Explanation

Encoder-only models use the **Transformer encoder** with **bidirectional self-attention**. Every token can attend to every other token in both directions. This produces deep, context-aware embeddings — the representation of "bank" changes based on whether "river" or "money" is nearby.

---

## 5.2 Architecture

```
Input: "The cat sat on the mat"

Token Embeddings + Positional Encoding
              ↓
    ┌─────────────────────┐
    │  Multi-Head Self-   │
    │  Attention (full)   │  ← BIDIRECTIONAL — every token sees all others
    │   Add & Layer Norm  │
    │  Feed-Forward Net   │
    │   Add & Layer Norm  │
    └─────────────────────┘
              ↓ × N layers

Output: Contextual embedding for EACH token
[The_vec] [cat_vec] [sat_vec] [on_vec] [the_vec] [mat_vec]
```

Each output vector captures the meaning of that token **in context** — not just its dictionary definition.

---

## 5.3 Key Properties

**Bidirectional context**: When encoding position 3 ("sat"), the model sees ALL other positions simultaneously — not just positions 0,1,2 (like a decoder). This gives richer representations.

**No generation capability**: Encoders produce embeddings, not sequences. They cannot generate new text.

**CLS token**: A special `[CLS]` token is prepended. Its final embedding aggregates sequence-level information and is used for classification tasks.

```
Input:  [CLS] The cat sat ... [SEP]
Output:  cls   t1   t2   t3  ...  sep
          ↑
     Used for classification
```

---

## 5.4 Major Encoder-Only Models

| Model      | Year | Key Innovation                             |
| ---------- | ---- | ------------------------------------------ |
| BERT       | 2018 | Bidirectional, MLM pre-training            |
| RoBERTa    | 2019 | Better training: more data, no NSP         |
| DistilBERT | 2019 | 40% smaller, 97% of BERT performance       |
| ALBERT     | 2019 | Factored embeddings, cross-layer sharing   |
| DeBERTa    | 2020 | Disentangled attention, better performance |
| ELECTRA    | 2020 | Replaced token detection pre-training      |
| XLM-R      | 2020 | 100 languages, cross-lingual               |

---

## 5.5 Pre-training Objectives

### Masked Language Modeling (MLM)

```
Input:  "The [MASK] sat on the mat"
Target: Predict "cat" at the [MASK] position

→ Forces model to use bidirectional context to predict masked words
→ Typically 15% of tokens masked:
  - 80% replaced with [MASK]
  - 10% replaced with random token
  - 10% kept as original (forces model to also predict unmasked tokens)
```

### Next Sentence Prediction (NSP) — original BERT

```
Sentence A: "The cat sat."
Sentence B: "It was comfortable."  → Label: IsNext (True)

Sentence A: "The cat sat."
Sentence B: "Paris is in France." → Label: NotNext (False)
```

NSP was later found to be unhelpful and removed in RoBERTa.

---

## 5.6 Fine-tuning Encoders

Encoders are fine-tuned by adding a task-specific head on top of pre-trained weights:

```
Classification:      [CLS] embedding → Linear → Softmax → class
Sequence Labeling:   Each token embedding → Linear → Softmax → label
Question Answering:  Each token → predict start/end span
```

---

## 5.7 Code Example — Fine-tuning with HuggingFace

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# Load pre-trained encoder model
model_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(
    model_name, num_labels=2  # binary classification
)

# Tokenize input
text = "I love this movie! It was fantastic."
inputs = tokenizer(
    text,
    return_tensors="pt",    # return PyTorch tensors
    padding=True,           # pad to max length
    truncation=True,        # truncate if > max_length
    max_length=512
)
# inputs: {'input_ids': tensor, 'attention_mask': tensor, 'token_type_ids': tensor}

# Forward pass
with torch.no_grad():
    outputs = model(**inputs)
    logits = outputs.logits  # (1, 2) — raw scores for each class

# Get prediction
predictions = torch.argmax(logits, dim=-1)
print(f"Predicted class: {predictions.item()}")  # 0 or 1

# For training — just pass labels:
# outputs = model(**inputs, labels=torch.tensor([1]))
# loss = outputs.loss  # cross-entropy loss, ready to backpropagate
```

---

## 5.8 When to Use Encoder Models

### ✅ Use Encoder Models for:

- Text classification (sentiment, toxicity, topic)
- Named Entity Recognition (NER)
- Question answering (extractive — find span in document)
- Sentence similarity / semantic search
- Text embeddings for retrieval
- Token classification (POS tagging, chunking)

### ❌ Don't Use Encoder Models for:

- Text generation (use GPT/LLaMA)
- Summarization (use BART/T5)
- Translation (use MarianMT/T5)
- Any task requiring new text generation

---

## 5.9 Interview Questions — Encoders

**Q1: What is the difference between encoder-only and decoder-only models?**

> Encoder-only (BERT): bidirectional self-attention, sees entire input simultaneously, produces contextual embeddings, used for understanding tasks (classification, NER). Decoder-only (GPT): causal (unidirectional) attention, only sees previous tokens, used for generation tasks.

**Q2: Why is BERT bidirectional and why does that matter?**

> BERT uses full self-attention where each token attends to all others. This is bidirectional because token position 5 can attend to positions 1,2,3,4,6,7... This produces richer representations. For example, "bank" in "river bank" vs "bank account" will have different embeddings because both surrounding words are incorporated.

**Q3: What is the CLS token?**

> A special classification token prepended to every input. After passing through all encoder layers, its embedding is a pooled representation of the entire sequence that aggregates information via attention. Used as input to a classification head for sentence-level tasks.

---

## 5.10 Summary

> ✅ **Encoder = bidirectional Transformer that produces contextual embeddings**
> ✅ **MLM pre-training forces learning from both left and right context**
> ✅ **CLS token = sequence-level summary for classification**
> ✅ **Best for: classification, NER, QA, embeddings**
> ✅ **Cannot generate text — that requires a decoder**

---

---

# 6. Decoder Models

## 6.1 Concept & Definition

### 🟢 Beginner Explanation

A decoder model is the "generation" half of the Transformer. It generates text **one token at a time**, each time only looking at what it has already generated (plus a prompt). This is how ChatGPT, GPT-4, LLaMA, etc. work.

### 🔵 Deeper Explanation

Decoder-only models use **causal (masked) self-attention**. When generating token at position `t`, the model can only attend to positions 0 through t-1. This prevents "looking at the future" during training and enables autoregressive generation.

---

## 6.2 Architecture

```
Input (during training): "The cat sat on"
Target:                  "cat sat on mat"

[Decoder Layer]
  ↓
Masked Self-Attention (causal — no future peeking)
  ↓
Feed-Forward Network
  ↓
Linear + Softmax → probability over vocabulary
```

**Causal mask ensures**:

- Position 1 ("cat") is predicted from "The" only
- Position 2 ("sat") is predicted from "The cat" only
- Position 3 ("on") is predicted from "The cat sat" only

---

## 6.3 Autoregressive Generation

At inference time:

```
Prompt: "Once upon a time"

Step 1: Model sees ["Once", "upon", "a", "time"]
        → predicts "there" (highest probability)

Step 2: Model sees ["Once", "upon", "a", "time", "there"]
        → predicts "was"

Step 3: Model sees [..., "there", "was"]
        → predicts "a"

... repeat until <EOS> token or max_length
```

This is called **autoregressive** or **causal** generation.

---

## 6.4 Training Objective

**Causal Language Modeling (CLM)** / **Next Token Prediction**:

```
Input:  The cat sat on the
Target: cat sat on the mat

Loss: Cross-entropy at each position:
  P("cat" | "The") × P("sat" | "The cat") × P("on" | ...) × ...
```

This is a purely self-supervised objective — any text is valid training data.

---

## 6.5 Generation Strategies

| Strategy        | How                                              | When to use                                           |
| --------------- | ------------------------------------------------ | ----------------------------------------------------- |
| Greedy          | Always pick highest probability token            | Fast, deterministic, but repetitive                   |
| Beam Search     | Keep top-k beams at each step                    | Better quality, slower, good for translation          |
| Top-k Sampling  | Sample from top-k tokens                         | More creative, diverse                                |
| Top-p (Nucleus) | Sample from minimum set summing to probability p | Best for creative text                                |
| Temperature     | Scale logits before softmax                      | Higher temp = more random; lower = more deterministic |

```python
# HuggingFace generation with different strategies
from transformers import GPT2LMHeadModel, GPT2Tokenizer

model = GPT2LMHeadModel.from_pretrained("gpt2")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

prompt = "The future of AI is"
inputs = tokenizer(prompt, return_tensors="pt")

# Greedy decoding
greedy_output = model.generate(inputs["input_ids"], max_new_tokens=50)

# Top-p sampling (most commonly used for quality generation)
sampled_output = model.generate(
    inputs["input_ids"],
    max_new_tokens=100,
    do_sample=True,         # enable sampling
    top_p=0.9,              # nucleus sampling: top 90% probability mass
    temperature=0.8,        # slightly less random than default
    repetition_penalty=1.2  # penalize repeating tokens
)
print(tokenizer.decode(sampled_output[0], skip_special_tokens=True))
```

---

## 6.6 Major Decoder-Only Models

| Model   | Year | Parameters | Key Feature                             |
| ------- | ---- | ---------- | --------------------------------------- |
| GPT-2   | 2019 | 1.5B       | Open-source, strong baseline            |
| GPT-3   | 2020 | 175B       | Few-shot learning emerged               |
| PaLM    | 2022 | 540B       | Chain-of-thought reasoning              |
| LLaMA   | 2023 | 7B-65B     | Open weights, efficient                 |
| Mistral | 2023 | 7B         | Grouped-query attention, sliding window |
| LLaMA-3 | 2024 | 8B-70B     | State-of-the-art open model             |
| GPT-4   | 2023 | Unknown    | Multimodal, RLHF aligned                |

---

## 6.7 The KV Cache

During generation, the model recomputes keys and values for all previous tokens at every step. **KV Cache** stores these:

```
Without cache: Generate 100 tokens → 100 forward passes, each computing all K,V
With cache:    Generate token 100 → use cached K,V from steps 1-99, only compute token 100
```

This gives ~100× speedup for longer sequences.

---

## 6.8 When to Use Decoder Models

### ✅ Use Decoder Models for:

- Text generation (stories, code, chat)
- Completion tasks (complete a sentence/document)
- Few-shot in-context learning
- Instruction following (with RLHF)
- Summarization (as CLM)
- Code completion (GitHub Copilot)

### ❌ Don't Use Decoder Models for:

- Token classification / NER (encoder better)
- Semantic similarity / embeddings (encoder better)
- Extractive QA — finding spans (encoder better)
- Tasks needing bidirectional context

---

## 6.9 Interview Questions — Decoders

**Q1: Why is causal masking needed in decoder models?**

> During training, we feed the entire target sequence at once for efficiency. Without causal masking, position 5 could attend to position 10 (the "answer"). This would let the model "cheat" and produce trivially good training loss without learning language. The mask enforces that each position can only see previous positions, matching inference behavior.

**Q2: What is the difference between a full encoder-decoder Transformer and a decoder-only model?**

> Full encoder-decoder (T5, BART): separate encoder reads input bidirectionally → decoder uses cross-attention to attend to encoder output while generating. Good for tasks with distinct input/output (translation, summarization). Decoder-only (GPT): single stack, everything (prompt + output) is processed with causal attention. Simpler, scales better, great for open-ended generation and instruction following.

**Q3: What is temperature in text generation?**

> Temperature T scales the logits before softmax: `probs = softmax(logits/T)`. T<1 sharpens distribution (more conservative/predictable), T>1 flattens it (more random/creative). T=0 is greedy (always pick max). T=1 is standard sampling.

---

## 6.10 Summary

> ✅ **Decoder = causal Transformer that generates text autoregressively**
> ✅ **Masked self-attention prevents looking at future tokens**
> ✅ **Trained with next-token prediction on any text data**
> ✅ **KV cache speeds up generation significantly**
> ✅ **Foundation of GPT, LLaMA, Claude, etc.**

---

---

# 7. BERT Models

## 7.1 Concept & Definition

### 🟢 Beginner Explanation

**BERT** (**B**idirectional **E**ncoder **R**epresentations from **T**ransformers) was released by Google in October 2018 and fundamentally changed NLP. Before BERT, you'd train a model from scratch for each task. BERT introduced the idea: _pre-train a massive model on general language, then fine-tune it cheaply on any task._

### 🔵 Deeper Explanation

BERT is an encoder-only Transformer trained on 3.3 billion words from BooksCorpus + English Wikipedia using two self-supervised objectives: Masked Language Modeling (MLM) and Next Sentence Prediction (NSP).

---

## 7.2 BERT Architecture Variants

| Model        | Layers | Hidden | Heads | Parameters |
| ------------ | ------ | ------ | ----- | ---------- |
| BERT-base    | 12     | 768    | 12    | 110M       |
| BERT-large   | 24     | 1024   | 16    | 340M       |
| DistilBERT   | 6      | 768    | 12    | 66M        |
| RoBERTa-base | 12     | 768    | 12    | 125M       |

---

## 7.3 BERT Input Format

```
Input: [CLS] sentence A [SEP] sentence B [SEP]

Token Embeddings:   Word piece embeddings
Position Embeddings: Absolute position (learned)
Segment Embeddings: Which sentence (A=0, B=1)

Final input = Token + Position + Segment embeddings
```

**WordPiece tokenization**: Handles unknown words by splitting into subwords.

```
"unbelievably" → ["un", "##believably"] or ["un", "##believe", "##ably"]
```

---

## 7.4 Pre-training in Detail

### MLM (Masked Language Modeling)

```
Original:  The quick brown fox jumps
Masked:    The [MASK] brown fox [MASK]
Task:      Predict "quick" and "jumps"
Loss:      Only on masked positions (15%)
```

**Masking strategy** (applied to 15% of tokens):

- 80% → replace with `[MASK]`
- 10% → replace with random token
- 10% → keep original (forces model to always attend to every position)

### NSP (Next Sentence Prediction)

```
Training pairs:
Positive: "The dog ran." + "It was fast."  → IsNext
Negative: "The dog ran." + "Paris is old." → NotNext
```

Later research (RoBERTa) showed NSP doesn't help and may hurt — removed in newer models.

---

## 7.5 Fine-tuning BERT for Different Tasks

BERT's power comes from fine-tuning. Add a small task-specific head on top:

### Text Classification

```
[CLS] output (768-dim) → Dropout → Linear(768→num_classes) → Softmax
```

### Token Classification (NER)

```
Each token output → Linear(768→num_labels) → Softmax per token
```

### Question Answering (SQuAD)

```
Each token output → Linear(768→2) → [start_logits, end_logits]
Answer = text span from start to end position
```

### Sentence Pair Tasks

```
[CLS] Q [SEP] Passage [SEP] → classify (entailment, etc.)
```

---

## 7.6 Code Example — BERT Fine-tuning

```python
from transformers import (BertTokenizer, BertForSequenceClassification,
                           Trainer, TrainingArguments)
from datasets import Dataset
import torch

# 1. Load tokenizer and model
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=2  # positive/negative
)

# 2. Prepare data
data = {
    "text": ["I love this film", "This was terrible", "Amazing movie"],
    "label": [1, 0, 1]
}
dataset = Dataset.from_dict(data)

def tokenize(batch):
    return tokenizer(batch["text"], padding=True,
                     truncation=True, max_length=128)

tokenized = dataset.map(tokenize, batched=True)

# 3. Training configuration
training_args = TrainingArguments(
    output_dir="./bert-sentiment",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    learning_rate=2e-5,          # small LR for fine-tuning pre-trained models
    warmup_ratio=0.1,            # warm up LR for first 10% of steps
    weight_decay=0.01,
    logging_steps=50,
)

# 4. Train
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized,
)
trainer.train()
```

---

## 7.7 BERT vs GPT Comparison

| Feature      | BERT                    | GPT                    |
| ------------ | ----------------------- | ---------------------- |
| Architecture | Encoder-only            | Decoder-only           |
| Attention    | Bidirectional           | Causal (left-to-right) |
| Pre-training | MLM + NSP               | Next token prediction  |
| Best at      | Understanding tasks     | Generation tasks       |
| Use cases    | Classification, NER, QA | Text generation, chat  |
| Fine-tuning  | Task-specific heads     | Prompt/instruction     |

---

## 7.8 BERT Successors

**RoBERTa** (Facebook, 2019):

- Remove NSP (found unhelpful)
- Train 10× longer with 10× more data
- Larger batch sizes, more masking
- Result: significantly better than BERT

**ALBERT** (Google, 2019):

- Factorized embedding matrix (smaller)
- Cross-layer parameter sharing (fewer parameters)
- Sentence Order Prediction instead of NSP

**DistilBERT** (HuggingFace, 2019):

- 6 layers instead of 12 (40% smaller)
- Knowledge distillation from BERT-base
- 97% of BERT performance, 60% faster

**ELECTRA** (Google, 2020):

- Replace tokens (not mask), train discriminator to detect replacements
- More efficient: uses ALL tokens for loss, not just 15%

---

## 7.9 Common Mistakes with BERT

| Mistake                                   | Correction                                        |
| ----------------------------------------- | ------------------------------------------------- |
| Using learning rate too high              | Use 1e-5 to 5e-5 for fine-tuning                  |
| Not using warmup                          | First 5-10% of steps, LR ramps up                 |
| Fine-tuning all layers when data is small | Freeze lower layers, only fine-tune top layers    |
| Using BERT for generation                 | BERT can't generate — use GPT or T5               |
| Exceeding 512 token limit                 | Use truncation, sliding window, or LongFormer     |
| Not normalizing inputs                    | BERT was trained on lowercase (bert-base-uncased) |

---

## 7.10 Interview Questions — BERT

**Q1: What is masked language modeling and why is it effective?**

> MLM masks 15% of input tokens randomly and asks the model to predict them. Unlike next-word prediction (which is left-to-right only), MLM forces BERT to use bidirectional context — both left and right of each masked position — to predict the mask. This produces richer representations than unidirectional pre-training.

**Q2: How do you fine-tune BERT for a classification task?**

> Add a linear layer on top of the [CLS] token's output embedding (768-dim for BERT-base). The [CLS] embedding acts as an aggregate representation of the input. Train end-to-end with small learning rate (2e-5 typically), with the pre-trained BERT weights updated by backpropagation along with the new classification head.

**Q3: Why is BERT limited to 512 tokens?**

> BERT uses learned absolute positional embeddings of size 512. Inputs longer than 512 don't have position embeddings. Also, the attention matrix is O(n²), making longer sequences expensive. Solutions: truncate, sliding window approach, LongFormer (sparse attention), or hierarchical pooling.

**Q4: BERT vs RoBERTa — which to use?**

> RoBERTa generally outperforms BERT because it removes NSP (which was found to hurt), trains longer with more data, uses dynamic masking (different masks each epoch), and larger batch sizes. Use RoBERTa-base instead of BERT-base for most tasks.

**Q5: Scenario — You need to do NER on medical text. What model and approach?**

> Start with a domain-specific model (BioBERT, PubMedBERT, or ClinicalBERT) that was pre-trained on medical text. Add a token classification head. Fine-tune on your NER dataset. Use entity-aware tokenization to handle medical abbreviations. Evaluate on entity-level F1.

---

## 7.11 Summary

> ✅ **BERT = encoder-only Transformer pre-trained with MLM + NSP**
> ✅ **Bidirectional context = richer representations than GPT**
> ✅ **Fine-tune by adding a task head on [CLS] or token outputs**
> ✅ **RoBERTa > BERT for most tasks (better pre-training)**
> ✅ **DistilBERT for production (smaller, faster, nearly as good)**
> ✅ **Cannot generate text — best for understanding/classification**

---

---

# 8. Convolutional Neural Networks (CNN)

## 8.1 Concept & Definition

### 🟢 Beginner Explanation

When you look at a photo of a cat, you don't analyze each pixel in isolation — you look for patterns: ears, whiskers, fur textures. You scan the image for local features. This is exactly what a **CNN** does: it uses small filters (kernels) that slide across the image to detect local patterns.

A **Convolutional Neural Network** is a neural network architecture specifically designed for processing **grid-structured data** like images, where local patterns matter.

### 🔵 Deeper Explanation

CNNs exploit two key properties of images:

1. **Local connectivity**: Nearby pixels are more related than distant pixels
2. **Translation invariance**: A cat's ear is a cat's ear whether it's in the top-left or bottom-right of the image

These properties are captured by:

- **Convolution**: detect patterns using sliding filters
- **Pooling**: downsample to build spatial hierarchy and translation invariance

---

## 8.2 How Convolution Works

### The Convolution Operation

```
Input Image (5×5):      Filter/Kernel (3×3):
┌─────────────────┐    ┌───────────┐
│ 1  0  1  0  0  │    │  1  0  1  │
│ 0  1  1  1  0  │  * │  0  1  0  │
│ 1  0  1  0  1  │    │  1  0  1  │
│ 0  0  1  1  0  │    └───────────┘
│ 0  1  0  1  1  │
└─────────────────┘

The filter slides across the image with stride 1.
At each position: element-wise multiply + sum = one output value.

Output (3×3 with no padding):
┌─────────────┐
│  4  3  4    │
│  2  4  3    │
│  2  3  4    │
└─────────────┘
```

### Key Parameters

**Kernel/Filter**: Small matrix of learnable weights (e.g., 3×3, 5×5).

**Stride**: How many pixels to slide the filter at each step.

- Stride=1: move 1 pixel at a time (dense output)
- Stride=2: move 2 pixels (halves output size)

**Padding**: Add zeros around the border.

- `padding='valid'` (no padding): output smaller than input
- `padding='same'` (add zeros): output same size as input

**Output size formula**:

```
output_size = floor((input_size - kernel_size + 2*padding) / stride) + 1

Example: input=32, kernel=3, padding=1, stride=1
output = (32 - 3 + 2) / 1 + 1 = 32  ← same size
```

---

## 8.3 CNN Building Blocks

### 1. Convolutional Layer

```python
nn.Conv2d(
    in_channels=3,    # RGB input (3 channels)
    out_channels=64,  # 64 different filters = 64 feature maps
    kernel_size=3,    # 3×3 filter
    stride=1,
    padding=1         # same padding
)
```

Each filter detects one type of feature (edge, color, texture). With 64 filters, the layer outputs 64 feature maps.

### 2. Activation Function (ReLU)

```
ReLU(x) = max(0, x)
```

Applied element-wise after convolution. Introduces non-linearity. Negative activations become 0 ("this filter didn't fire here").

### 3. Pooling Layer

```
Max Pooling (2×2, stride=2):    Average Pooling:
┌─────────────┐                  ┌─────────────┐
│ 1  3  2  4  │    →  3  4       │ 1  3  2  4  │  → 2.25  2.75
│ 5  6  2  1  │    →  6  5       │ 5  6  2  1  │  → 4.75  1.25
│ 2  1  4  5  │    → ...         └─────────────┘
│ 3  0  2  3  │
└─────────────┘
```

Max pooling: takes maximum in each window — preserves the most "fired" response.

- Reduces spatial dimensions (2× with 2×2 pooling)
- Increases translation invariance
- Reduces computation

### 4. Batch Normalization

Normalizes activations within a batch:

```
x_normalized = (x - μ_batch) / σ_batch
output = γ * x_normalized + β  (learnable γ and β)
```

Benefits: Faster training, allows higher learning rates, acts as mild regularizer.

### 5. Fully Connected Layer

After multiple conv+pool layers, flatten and apply MLP for final classification:

```
7×7×512 feature map → Flatten → 25088-dim vector → FC → 4096 → FC → num_classes
```

---

## 8.4 CNN Architecture — Full View

```
Input Image (224×224×3)
        ↓
Conv(64 filters, 3×3) + ReLU → (224×224×64)
        ↓
Conv(64 filters, 3×3) + ReLU → (224×224×64)
        ↓
MaxPool(2×2) → (112×112×64)  [spatial downsample]
        ↓
Conv(128 filters, 3×3) + ReLU → (112×112×128)
        ↓
MaxPool(2×2) → (56×56×128)
        ↓
Conv(256 filters, 3×3) + ReLU → (56×56×256)
        ↓
MaxPool(2×2) → (28×28×256)
        ↓
GlobalAveragePool → (256,)
        ↓
FC(1000) + Softmax → class probabilities
```

Early layers: detect edges, colors
Middle layers: detect textures, shapes
Deep layers: detect objects, parts

---

## 8.5 Famous CNN Architectures

| Architecture        | Year | Key Innovation                            | ImageNet Top-5 Error |
| ------------------- | ---- | ----------------------------------------- | -------------------- |
| LeNet-5             | 1998 | First successful CNN                      | MNIST ~1%            |
| AlexNet             | 2012 | Deep CNN, GPU, ReLU, Dropout              | 15.3%                |
| VGG-16/19           | 2014 | Very deep, small 3×3 kernels              | 7.3%                 |
| Inception/GoogLeNet | 2014 | Inception modules, 1×1 convolutions       | 6.7%                 |
| ResNet              | 2015 | Skip connections, very deep (152 layers)  | 3.57%                |
| DenseNet            | 2017 | Dense connections between all layers      | 3.46%                |
| EfficientNet        | 2019 | Compound scaling (depth/width/resolution) | 2.9%                 |

---

## 8.6 Residual Networks (ResNet)

The key innovation enabling very deep CNNs:

```
Standard:   x → Conv → ReLU → Conv → ReLU → output

ResNet:     x → Conv → ReLU → Conv → (+x) → ReLU → output
                                      ↑
                              skip connection ("residual")
```

The skip connection means the layer only needs to learn the **residual** (difference from identity). If `F(x)` is the learned transformation:

```
output = F(x) + x
```

**Why this works**: Gradient can flow directly through the skip connection without going through the convolution layers. Enables training 50, 101, even 152 layer networks.

---

## 8.7 Code Example (PyTorch)

```python
import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    """Basic ResNet residual block."""
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        # First conv: may change channels and spatial size
        self.conv1 = nn.Conv2d(in_channels, out_channels,
                               kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        # Second conv: always same size
        self.conv2 = nn.Conv2d(out_channels, out_channels,
                               kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Shortcut: needed if channels/spatial size changes
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = x                       # save input for skip connection
        out = self.relu(self.bn1(self.conv1(x)))  # first conv
        out = self.bn2(self.conv2(out))            # second conv (no relu yet)
        out += self.shortcut(identity)             # add skip connection
        out = self.relu(out)                       # relu AFTER addition
        return out

class SimpleCNN(nn.Module):
    """Simple CNN for image classification."""
    def __init__(self, num_classes=10):
        super().__init__()
        # Initial feature extraction
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),  # 3→64 channels
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                              # halve spatial size
            ResidualBlock(64, 128, stride=2),             # 64→128, halve
            ResidualBlock(128, 256, stride=2),            # 128→256, halve
        )
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)   # → 1×1
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.features(x)          # (batch, 256, H', W')
        x = self.global_avg_pool(x)   # (batch, 256, 1, 1)
        x = x.view(x.size(0), -1)     # (batch, 256) — flatten
        x = self.classifier(x)        # (batch, num_classes)
        return x

# Test
model = SimpleCNN(num_classes=10)
x = torch.randn(4, 3, 32, 32)  # batch=4, RGB, 32×32
print(model(x).shape)  # torch.Size([4, 10])
```

---

## 8.8 Transfer Learning with CNNs

Pre-trained CNNs (trained on ImageNet) are powerful feature extractors:

```python
import torchvision.models as models

# Option 1: Feature extraction (freeze backbone)
model = models.resnet50(pretrained=True)
for param in model.parameters():
    param.requires_grad = False          # freeze all layers
model.fc = nn.Linear(2048, num_classes)  # replace final layer only
# Train: only final layer's params update

# Option 2: Fine-tuning (unfreeze some layers)
model = models.resnet50(pretrained=True)
# Unfreeze last few layers
for name, param in model.named_parameters():
    if "layer4" in name or "fc" in name:  # unfreeze layer4 + FC
        param.requires_grad = True
    else:
        param.requires_grad = False
```

**Rule of thumb for transfer learning**:

- Small dataset + similar domain: freeze most, fine-tune only top layers
- Small dataset + different domain: freeze early layers, retrain later
- Large dataset + any domain: fine-tune entire model with small LR

---

## 8.9 CNN vs Transformer for Vision

| Feature          | CNN                                       | Vision Transformer (ViT)                |
| ---------------- | ----------------------------------------- | --------------------------------------- |
| Inductive bias   | Strong (locality, translation invariance) | Weak (learned from data)                |
| Small data       | ✅ Good                                   | ❌ Needs more data                      |
| Large data       | ✅ Good                                   | ✅ Excellent (can surpass CNN)          |
| Interpretability | Filters are somewhat interpretable        | Less interpretable                      |
| Efficiency       | ✅ Very efficient                         | ❌ Quadratic in patches                 |
| When to use      | Limited data, efficiency required         | Large datasets, SOTA performance needed |

---

## 8.10 Practical Use Cases

| Use Case             | CNN Type                | Example                  |
| -------------------- | ----------------------- | ------------------------ |
| Image Classification | Standard CNN / ResNet   | Cat vs Dog classifier    |
| Object Detection     | CNN + Detection head    | YOLO, Faster R-CNN       |
| Image Segmentation   | Encoder-Decoder CNN     | U-Net (medical), DeepLab |
| Face Recognition     | CNN + metric learning   | FaceNet                  |
| Medical Imaging      | CNN + Transfer Learning | Chest X-ray diagnosis    |
| Document OCR         | CNN + RNN/Transformer   | Google Lens              |
| Style Transfer       | CNN feature matching    | Prisma app               |

---

## 8.11 Common Mistakes

| Mistake                           | Correction                                       |
| --------------------------------- | ------------------------------------------------ |
| Not normalizing images            | Normalize to [0,1] or ImageNet stats             |
| Not using BatchNorm               | Add BN after every conv layer                    |
| No data augmentation              | Use random crop, flip, color jitter              |
| Too large kernel sizes            | Prefer 3×3 stacked (VGG lesson)                  |
| Not using pretrained weights      | Always start from ImageNet weights when possible |
| Forgetting global average pooling | Removes FC's fixed spatial size dependency       |

---

## 8.12 Interview Questions — CNN

**Q1: What is the intuition behind convolutional layers?**

> Convolutional layers exploit spatial locality and translation invariance. A 3×3 filter detects local patterns (edge, corner) at each position. The same filter is reused across all positions (weight sharing), so if it detects a horizontal edge, it does so regardless of where in the image. Multiple filters detect different features simultaneously.

**Q2: Why use multiple small kernels (3×3) instead of one large kernel (7×7)?**

> Two stacked 3×3 conv layers have the same receptive field as one 7×7 layer, but: (a) fewer parameters (2×3×3=18 vs 49), (b) two ReLU activations instead of one → more non-linearity → more expressive. This is the key insight from VGGNet.

**Q3: What is the vanishing gradient problem in deep CNNs and how does ResNet solve it?**

> In deep CNNs without skip connections, gradients shrink as they backpropagate through many layers. ResNet's skip connection (`output = F(x) + x`) creates a gradient highway: gradient can flow directly through the identity path without going through conv layers. The conv layers only need to learn the residual, making optimization easier.

**Q4: What is Global Average Pooling and why use it?**

> GAP averages each feature map to a single number. For a 7×7×512 feature map, GAP produces a 512-dim vector. Benefits: removes the need for large FC layers (which have many parameters), reduces overfitting, allows any input image size, and each value naturally represents how much a particular feature is present globally.

**Q5: Scenario — You have 1000 medical images and need to classify tumor types. What approach?**

> Use transfer learning with a pre-trained ResNet-50 (ImageNet weights). Freeze all layers initially. Replace final FC layer with one matching your classes. Train only the new head first. Then unfreeze and fine-tune with very low LR (1e-5). Use aggressive augmentation (flip, rotate, brightness, elastic). Use class weights for imbalance. Evaluate with AUC-ROC.

---

## 8.13 Summary

> ✅ **CNN = spatial feature extractor using sliding filters**
> ✅ **Conv layer detects patterns; pooling downsizes and adds invariance**
> ✅ **ResNet's skip connections enable training very deep networks**
> ✅ **Transfer learning from ImageNet = almost always start here**
> ✅ **Early layers = edges, deep layers = complex objects**
> ✅ **3×3 kernels stacked > single large kernel**

---

---

# 9. Final Comparison Tables

## 9.1 Model Architecture Comparison

| Model               | Type              | Attention          | Parallelizable | Best For                       |
| ------------------- | ----------------- | ------------------ | -------------- | ------------------------------ |
| RNN                 | Recurrent         | None               | ❌ Sequential  | Very short sequences           |
| LSTM                | Recurrent + gates | None               | ❌ Sequential  | Moderate sequences             |
| GRU                 | Recurrent + gates | None               | ❌ Sequential  | Moderate sequences (efficient) |
| Transformer Encoder | Feedforward       | Bidirectional Self | ✅ Full        | Understanding, classification  |
| Transformer Decoder | Feedforward       | Causal Self        | ✅ Training    | Generation                     |
| Encoder-Decoder     | Feedforward       | Self + Cross       | ✅ Training    | Translation, summarization     |
| CNN                 | Convolutional     | None               | ✅ Full        | Images, local patterns         |

## 9.2 Task → Model Recommendation

| Task                     | Recommended Model     | Why                                 |
| ------------------------ | --------------------- | ----------------------------------- |
| Sentiment Analysis       | BERT/RoBERTa          | Bidirectional context, fine-tunable |
| Text Generation          | GPT/LLaMA             | Causal, autoregressive              |
| Machine Translation      | T5 / MarianMT         | Encoder-decoder                     |
| Named Entity Recognition | BERT + token head     | Token-level classification          |
| Question Answering       | BERT / RoBERTa        | Span extraction                     |
| Image Classification     | ResNet / EfficientNet | Proven, efficient                   |
| Object Detection         | YOLO / Faster R-CNN   | Speed vs accuracy trade-off         |
| Text Summarization       | BART / T5             | Encoder-decoder                     |
| Semantic Search          | bi-encoder (SBERT)    | Fast embedding lookup               |
| Chatbot                  | GPT / LLaMA + RLHF    | Open-ended generation               |

## 9.3 Performance vs Complexity

```
Performance
    ▲
    │                                    GPT-4, LLaMA-3
    │                           BERT, RoBERTa, T5
    │                   BiLSTM + Attention
    │           LSTM, GRU
    │    RNN
    └──────────────────────────────────────► Complexity/Data Required
```

## 9.4 RNN → LSTM → Transformer — The Evolution

```
1986: Backpropagation → Feedforward Neural Networks
1990: RNN → Sequential processing, but vanishing gradient
1997: LSTM → Gates solve vanishing gradient
2014: GRU → Simpler LSTM variant
2015: Seq2Seq + Attention → Dynamic context vectors
2017: Transformer → Attention Is All You Need (Parallelization)
2018: BERT → Pre-training revolution (encoder)
2018: GPT-1 → Autoregressive LM (decoder)
2019: GPT-2, RoBERTa, T5 → Scale matters
2020: GPT-3 → Few-shot learning emerges
2022: ChatGPT → RLHF + instruction following
2023: LLaMA, GPT-4, Claude → Open + closed SOTA
2024: LLaMA-3, Gemini → Multimodal, efficiency
```

---

---

# 10. Revision Checklist

## ✅ RNN

- [ ] I can explain what a hidden state is and how it flows through time
- [ ] I understand BPTT and the vanishing gradient problem
- [ ] I know why RNNs fail on long sequences
- [ ] I can implement a simple RNN in PyTorch

## ✅ LSTM

- [ ] I can explain all 3 gates (forget, input, output) and the cell state
- [ ] I understand how LSTM solves vanishing gradients (additive updates)
- [ ] I know the difference between h_t and C_t
- [ ] I understand BiLSTM and when to use it
- [ ] I can explain GRU vs LSTM trade-offs

## ✅ Attention Mechanism

- [ ] I can explain Q, K, V with an analogy
- [ ] I know the scaled dot-product formula: softmax(QK^T/√d_k)·V
- [ ] I understand why we scale by √d_k
- [ ] I can explain multi-head attention and why multiple heads help
- [ ] I understand self-attention vs cross-attention

## ✅ Transformer

- [ ] I can sketch the encoder-decoder architecture
- [ ] I understand what positional encoding does and why it's needed
- [ ] I know what the FFN, Add&Norm, and residual connections do
- [ ] I understand causal masking and padding masking
- [ ] I know why Transformers scale better than RNNs

## ✅ Encoder Models (BERT)

- [ ] I understand MLM and why bidirectionality matters
- [ ] I know how to fine-tune BERT for classification, NER, QA
- [ ] I understand the [CLS] token's role
- [ ] I know RoBERTa > BERT and why
- [ ] I can use HuggingFace to load and fine-tune BERT

## ✅ Decoder Models

- [ ] I understand autoregressive generation
- [ ] I know how causal masking works
- [ ] I can explain different generation strategies (greedy, top-p, etc.)
- [ ] I know what KV cache is and why it matters
- [ ] I understand the difference between GPT and BERT

## ✅ CNN

- [ ] I understand convolution operation (filter, stride, padding)
- [ ] I know what pooling does and why it helps
- [ ] I understand residual connections in ResNet
- [ ] I can apply transfer learning from ImageNet
- [ ] I know when to use CNN vs Transformer for vision

---

## 📋 Interview Quick Reference

### Must-Know Formulas

```
Attention:       softmax(QK^T / √d_k) · V
LSTM cell:       C_t = f_t ⊙ C_{t-1} + i_t ⊙ g_t
Forget gate:     f_t = σ(W_f · [h_{t-1}, x_t] + b_f)
Conv output:     (input - kernel + 2*padding) / stride + 1
Transformer FFN: max(0, xW_1+b_1)W_2+b_2
```

### Key Numbers to Remember

```
BERT-base:       12 layers, 768 hidden, 12 heads, 110M params
BERT-large:      24 layers, 1024 hidden, 16 heads, 340M params
Original Transf: 6 encoder + 6 decoder, d_model=512, 8 heads, d_ff=2048
ResNet-50:       ~25M parameters
Optimal LR for BERT fine-tuning: 1e-5 to 5e-5
BERT max tokens: 512
MLM masking:     15% of tokens
```

### The 5 Most Common Interview Questions

1. **Vanishing gradient** → RNN → LSTM gates → additive cell state update
2. **Self-attention vs cross-attention** → same sequence vs different sequences
3. **Encoder vs Decoder** → bidirectional vs causal, understanding vs generation
4. **Why Transformers > RNNs** → parallelization + O(1) path length
5. **Transfer learning** → pre-train on large data, fine-tune on task

---

## 🚀 HuggingFace Cheatsheet

```python
# Load any model in 3 lines
from transformers import AutoTokenizer, AutoModel
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model = AutoModel.from_pretrained("bert-base-uncased")

# Tokenize
inputs = tokenizer("Hello world", return_tensors="pt",
                    padding=True, truncation=True, max_length=512)

# Generate with GPT
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("gpt2")
output = model.generate(inputs["input_ids"],
                         max_new_tokens=100, do_sample=True,
                         top_p=0.9, temperature=0.8)

# Classify with BERT
from transformers import pipeline
classifier = pipeline("text-classification", model="distilbert-base-uncased-finetuned-sst-2-english")
result = classifier("I love this movie!")
# [{'label': 'POSITIVE', 'score': 0.9998}]

# NER
ner = pipeline("ner", model="dbmdz/bert-large-cased-finetuned-conll03-english")
entities = ner("Barack Obama was born in Hawaii.")

# Question Answering
qa = pipeline("question-answering", model="deepset/roberta-base-squad2")
answer = qa(question="Where was Obama born?",
             context="Barack Obama was born in Honolulu, Hawaii.")
```

---

## 📚 Recommended Learning Path

**Week 1: Foundations**

- Implement RNN from scratch in NumPy
- Implement LSTM cell equations manually
- Understand backpropagation

**Week 2: Attention & Transformers**

- Implement scaled dot-product attention from scratch
- Build a minimal Transformer encoder
- Read "Attention Is All You Need" (Vaswani et al., 2017)

**Week 3: BERT & Encoders**

- Fine-tune BERT on a classification task (SST-2)
- Try BERT for NER (CoNLL-2003)
- Compare BERT vs RoBERTa vs DistilBERT performance

**Week 4: Decoders & Generation**

- Use GPT-2 for text generation with different strategies
- Fine-tune a decoder model on a custom dataset
- Explore prompt engineering

**Week 5: CNNs & Vision**

- Train a CNN from scratch on CIFAR-10
- Apply transfer learning (ResNet-50 → custom dataset)
- Explore data augmentation techniques

**Week 6: Integration & Projects**

- Build an end-to-end NLP pipeline (sentiment → BERT)
- Build an image classifier with transfer learning
- Implement a simple seq2seq model

---

_This guide covers the core of deep learning for NLP and Vision. The field moves fast — keep up with Hugging Face, arXiv (cs.LG, cs.CL), and Papers With Code._

---

**Document Stats**: ~10,000 words | ~45 pages equivalent | 6 major topics | 40+ interview Q&As | 8 code examples
