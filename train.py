"""Trains the review classifier of SentimentClassificationModel.ipynb and tests it once.

    python train.py                     vocabulary from the training part only
    python train.py --vocab all         vocabulary from all 50,000 reviews, as in the notebook

Downloads the dataset into data/. Writes model.pt and epochs.csv to the folder given by --out, adds a line to runs.csv there.
"""
import argparse
import os
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')      # without it an LSTM on a GPU gives other numbers every time

import nltk
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import LSTM, MAX_LEN, to_ids, words_of

# The file and the version the notebook used. Downloads without an account.
DATA_URL = ('https://www.kaggle.com/api/v1/datasets/download/'
            'bhavikjikadara/imdb-dataset-sentiment-analysis?datasetVersionNumber=1')
DATA = Path('data/imdb.zip')
SPECIAL = ['<pad>', '<unk>', '<bos>', '<eos>']


def read_reviews(path=DATA):
    path = Path(path)
    if not path.exists():
        if path != DATA:      # someone's own file: do not save the zip under its name
            sys.exit(f'{path} not found. Without --data the reviews are downloaded.')
        print(f'Downloading 26 MB to {path}')
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix('.part')
        urllib.request.urlretrieve(DATA_URL, part)
        part.replace(path)
    return pd.read_csv(path)


def read_stop_words(folder='data'):
    """Common English words that carry little meaning. The list also has "not", "no" and "nor"."""
    nltk.data.path.insert(0, folder)
    nltk.download('stopwords', download_dir=folder, quiet=True)
    return set(nltk.corpus.stopwords.words('english'))


def prepare(df, stop_words):
    """Adds the words the model will see and the answer: 1 for a positive review, 0 for a negative one."""
    return df.assign(words=[words_of(text, stop_words) for text in df['review']], positive=(df['sentiment'] == 'positive').astype(int))


def build_vocab(texts, min_freq=2):
    count = Counter(word for words in texts for word in words)
    return {word: i for i, word in enumerate(SPECIAL + [w for w, n in count.items() if n >= min_freq])}


def split(df):
    """80% to train, 10% to choose the epoch, 10% to test. The same rows as in the notebook."""
    train, rest = train_test_split(df, test_size=0.2, random_state=42, shuffle=True)
    return train, *train_test_split(rest, test_size=0.5, random_state=42, shuffle=True)


def loader(df, vocab, shuffle=False):
    ids = torch.tensor([to_ids(words, vocab) for words in df['words']])
    return DataLoader(TensorDataset(ids, torch.tensor(df['positive'].to_numpy(), dtype=torch.float)), batch_size=32, shuffle=shuffle)


def train_epoch(model, batches, loss_func, optimizer, device):
    model.train()
    total = 0
    for ids, labels in batches:
        optimizer.zero_grad()
        loss = loss_func(model(ids.to(device)), labels.to(device))
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(batches)


@torch.no_grad()
def evaluate(model, batches, loss_func, device):
    """Returns the loss and, for every review, whether the answer was right."""
    model.eval()
    total, right = 0, []
    for ids, labels in batches:
        logits = model(ids.to(device))
        total += loss_func(logits, labels.to(device)).item()
        right.append(torch.round(torch.sigmoid(logits)).cpu() == labels)
    return total / len(batches), torch.cat(right)


def fit(model, train_batches, val_batches, epochs, device):
    """Leaves the model with the weights of the epoch that had the lowest validation loss."""
    loss_func = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=1)
    history, best = [], None
    for epoch in range(1, epochs + 1):
        start = time.time()
        train_loss = train_epoch(model, train_batches, loss_func, optimizer, device)
        val_loss, right = evaluate(model, val_batches, loss_func, device)
        history.append({'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss, 'val_acc': right.float().mean().item()})
        print(f'Epoch {epoch}/{epochs}  train loss {train_loss:.4f}  val loss {val_loss:.4f}  val acc {history[-1]["val_acc"]:.4f}  '
              f'{time.time() - start:.0f} s', flush=True)
        scheduler.step(val_loss)
        if best is None or val_loss < history[best]['val_loss']:
            best, weights = epoch - 1, {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif epoch - 1 - best > 2:
            print('Validation loss has not improved for three epochs, stopping.')
            break
    model.load_state_dict(weights)
    return history, history[best]


def linear_model(train, test):
    """A plain comparison on the same words and rows: word counts weighted by rarity and logistic regression.
    Words found in a single training review are left out. All other settings are the defaults of scikit-learn."""
    tfidf = TfidfVectorizer(analyzer=lambda words: words, min_df=2)
    model = LogisticRegression().fit(tfidf.fit_transform(train['words']), train['positive'])
    return model.score(tfidf.transform(test['words']), test['positive'])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--vocab', choices=['train', 'all'], default='train', help='reviews the vocabulary is built from')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--seed', type=int, default=42, help='first weights, dropout and order of the batches; the split is always the same')
    p.add_argument('--data', default=DATA, help='IMDB_dataset.csv or its zip; without this option it is downloaded to %(default)s')
    p.add_argument('--out', default='out')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()

    stop_words = read_stop_words()
    df = prepare(read_reviews(args.data), stop_words)
    train, val, test = split(df)
    vocab = build_vocab((df if args.vocab == 'all' else train)['words'])
    copies = torch.tensor(test['words'].map(tuple).isin(set(train['words'].map(tuple))).to_numpy())
    print(f'{len(train):,} reviews to train, {len(val):,} to validate, {len(test):,} to test. {int(copies.sum())} test reviews also occur in training.')
    print(f'Vocabulary: {len(vocab):,} entries, from {args.vocab} reviews. '
          f'{(df["words"].str.len() + 2 > MAX_LEN).mean():.1%} of reviews are longer than {MAX_LEN} positions and get cut.')

    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    model = LSTM(len(vocab)).to(args.device)
    print(f'{sum(x.numel() for x in model.parameters()):,} parameters, seed {args.seed}, {args.device}, torch {torch.__version__}')
    start = time.time()
    history, best = fit(model, loader(train, vocab, shuffle=True), loader(val, vocab), args.epochs, args.device)
    test_loss, right = evaluate(model, loader(test, vocab), nn.BCEWithLogitsLoss(), args.device)
    if args.device.startswith('cuda'):
        torch._C._cudnn_clear_dropout_state()      # without it torch 2.14 on Windows ends a finished run with an error code
    result = {'vocab': args.vocab, 'seed': args.seed, 'max_epochs': args.epochs, 'epochs': len(history), 'best_epoch': best['epoch'], 'val_acc': best['val_acc'],
              'test_loss': test_loss, 'test_acc': right.float().mean().item(), 'test_acc_without_copies': right[~copies].float().mean().item()}
    print(f'Test of epoch {best["epoch"]}: loss {test_loss:.4f}, accuracy {result["test_acc"]:.4f}, '
          f'{result["test_acc_without_copies"]:.4f} without the copies. {(time.time() - start) / 60:.0f} minutes.')

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({'weights': model.state_dict(), 'vocab': vocab, 'stop_words': sorted(stop_words)}, out / 'model.pt')
    pd.DataFrame(history).round(4).to_csv(out / 'epochs.csv', index=False)
    pd.DataFrame([result]).round(4).to_csv(out / 'runs.csv', mode='a', header=not (out / 'runs.csv').exists(), index=False)

    always = (test['positive'] == train['positive'].mode()[0]).mean()
    print(f'For comparison, on the same test reviews: the same answer every time {always:.4f}, '
          f'linear model on word counts {linear_model(train, test):.4f}')


if __name__ == '__main__':
    main()
