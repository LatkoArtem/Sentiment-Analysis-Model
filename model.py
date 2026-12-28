"""Text preparation and the network, as in SentimentClassificationModel.ipynb. Used by train.py and predict.py."""
import re
import string

import torch
import torch.nn.functional as F
from torch import nn

MAX_LEN = 256
PAD, UNK, BOS, EOS = range(4)
PUNCTUATION = str.maketrans('', '', string.punctuation)


def clean_text(text):
    text = re.sub(r'<.*?>', '', text.lower())
    text = re.sub(r'[^\w\s]', '', text.translate(PUNCTUATION))
    return re.sub(r'\s+', ' ', text).strip()


def words_of(text, stop_words):
    return [word for word in clean_text(text).split() if word not in stop_words]


def to_ids(words, vocab):
    """<bos>, the words, <eos>, then padding. A longer review loses its end, <eos> included."""
    ids = [BOS] + [vocab.get(word, UNK) for word in words] + [EOS]
    return (ids + [PAD] * (MAX_LEN - len(ids)))[:MAX_LEN]


class Attention(nn.Module):
    """Gives every position a weight and returns the weighted sum. Padding is not masked, as in the notebook."""
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim * 2, hidden_dim)
        self.v = nn.Parameter(torch.rand(hidden_dim))

    def forward(self, lstm_output):
        weights = F.softmax(torch.tanh(self.attn(lstm_output)) @ self.v, dim=1)
        return torch.bmm(weights.unsqueeze(1), lstm_output).squeeze(1), weights


class LSTM(nn.Module):
    def __init__(self, vocab_size, input_size=128, hidden_size=64, drop_p=0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, input_size, padding_idx=PAD)
        self.layer_norm = nn.LayerNorm(input_size)
        self.dropout = nn.Dropout(drop_p)
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=2, batch_first=True, bidirectional=True, dropout=drop_p)
        self.attention = Attention(hidden_size)
        self.fc = nn.Linear(hidden_size * 2, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(self.dropout(self.layer_norm(self.embedding(x))))
        context, _ = self.attention(lstm_out)
        return self.fc(self.dropout(context)).squeeze(1)
