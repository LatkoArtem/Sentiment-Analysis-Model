"""The second version of the network and a fine-tuned DistilBERT, trained and tested the same way.

    python train_new.py network --seed 0        an LSTM trained from nothing, 4 million parameters
    python train_new.py distilbert --seed 0     distilbert-base-uncased, 67 million parameters
    python train_new.py network --drop-negations    the same network with "not", "no", "nor" and "n't" taken out of every text
    python train_new.py distilbert --short     also one to three sentences from every review, with the answer of the review
    python train_new.py distilbert --try 200    200 steps on a few reviews to see the speed and the memory

Both read the same pieces of words: nothing is removed, "not" and the punctuation stay. The state is saved every few minutes
to out/<model>-<seed>/, and the same command goes on from there. The answers on the test go to out/answers/.
"""
import argparse
import os
import re
import time
from pathlib import Path

os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')
os.environ.setdefault('USE_HUB_KERNELS', '0')      # transformers would otherwise download compiled code from the Hub

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from evaluation import phrases, reviews, save_answers

BASE = 'distilbert/distilbert-base-uncased'
REVISION = '12040accade4e8a0f71eabdb258fecc2e7e948be'
MAX_LEN = 512
PAD, CLS, SEP = 0, 101, 102
NEGATIONS = re.compile(r"\b(?:not|no|nor)\b|n['’]t\b", re.IGNORECASE)
SETTINGS = {'network': dict(epochs=5, batch=64, lr=2e-3, decay=1e-2, warmup=.05),
            'distilbert': dict(epochs=2, batch=16, lr=3e-5, decay=1e-2, warmup=.1)}


def tokenizer():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(hf_hub_download(BASE, 'tokenizer.json', revision=REVISION))
    tok.no_truncation()
    tok.no_padding()
    return tok


def encode(texts, tok, max_len=MAX_LEN, drop=False):
    """Numbers of the pieces of words. A line break becomes a space. A review that is too long keeps its first quarter
    and its end, where the verdict usually is, and loses the middle."""
    out = []
    for start in range(0, len(texts), 1000):
        part = [re.sub(r'<[^>]*>', ' ', NEGATIONS.sub('', text) if drop else text) for text in list(texts[start:start + 1000])]
        for found in tok.encode_batch(part, add_special_tokens=False):
            ids = found.ids
            if len(ids) > max_len - 2:
                head = max_len // 4
                ids = ids[:head] + ids[len(ids) - (max_len - 2 - head):]
            out.append(np.array([CLS, *ids, SEP], dtype=np.int32))
    return out


STOPS = [999, 1012, 1029]      # ! . ?


def short(item, rng):
    """One to three sentences in a row from a review. The page reads single sentences, and whole reviews never look like that."""
    ends = np.flatnonzero(np.isin(item[:-1], STOPS)) + 1
    starts = np.r_[1, ends]
    first = rng.integers(len(starts))
    end = np.r_[ends, len(item) - 1][min(first + rng.integers(3), len(ends))]
    return np.r_[CLS, item[starts[first]:end], SEP].astype(np.int32) if end - starts[first] > 2 else np.r_[CLS, item[1:-1][-40:], SEP].astype(np.int32)


class Network(nn.Module):
    """One LSTM layer in both directions, then the largest and the mean value over the real positions, padding left out."""
    def __init__(self, vocab=30522, size=128, hidden=128, drop=.4):
        super().__init__()
        self.embedding = nn.Embedding(vocab, size, padding_idx=PAD)
        self.dropout = nn.Dropout(drop)
        self.lstm = nn.LSTM(size, hidden, batch_first=True, bidirectional=True)
        self.out = nn.Sequential(nn.Linear(hidden * 4, 64), nn.ReLU(), nn.Dropout(drop), nn.Linear(64, 1))

    def forward(self, ids, mask):
        x = self.embedding(ids)
        # the same values are dropped at every position, so a neighbour cannot give them away
        x = x * self.dropout(torch.ones_like(x[:, :1]))
        packed = pack_padded_sequence(x, mask.sum(1).cpu(), batch_first=True, enforce_sorted=False)
        x, _ = pad_packed_sequence(self.lstm(packed)[0], batch_first=True, total_length=ids.shape[1])
        gone = (mask == 0).unsqueeze(-1)
        mean = x.masked_fill(gone, 0).sum(1) / mask.sum(1, keepdim=True)
        return self.out(torch.cat([x.masked_fill(gone, -1e4).amax(1), mean], dim=1)).squeeze(1)


class DistilBert(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        from transformers import DistilBertForSequenceClassification
        self.bert = DistilBertForSequenceClassification(config) if config else \
            DistilBertForSequenceClassification.from_pretrained(BASE, revision=REVISION, num_labels=1)

    def forward(self, ids, mask):
        return self.bert(input_ids=ids, attention_mask=mask).logits.squeeze(1)


def build(kind):
    return Network() if kind == 'network' else DistilBert()


def collate(items, device):
    ids = np.full((len(items), max(map(len, items))), PAD, dtype=np.int64)
    for row, item in zip(ids, items):
        row[:len(item)] = item
    ids = torch.from_numpy(ids).to(device)
    return ids, (ids != PAD).long()


def batches(lengths, size, seed):
    """Reviews of a similar length go together, so little padding is computed. The order depends only on the seed."""
    rng = np.random.default_rng(seed)
    order, out = rng.permutation(len(lengths)), []
    for start in range(0, len(order), size * 50):
        part = order[start:start + size * 50]
        part = part[np.argsort(lengths[part], kind='stable')]
        out += [part[i:i + size] for i in range(0, len(part), size)]
    return [out[i] for i in rng.permutation(len(out))]


@torch.no_grad()
def logits_of(model, items, device, pieces=8192):
    """As many texts at a time as fit into this many pieces, so that long ones do not need more memory than training."""
    model.eval()
    order, out = np.argsort([len(x) for x in items], kind='stable')[::-1], np.empty(len(items))
    start = 0
    while start < len(order):
        part = order[start:start + min(64, max(1, pieces // len(items[order[start]])))]
        with torch.autocast('cuda', torch.float16, enabled=device == 'cuda'):
            out[part] = model(*collate([items[i] for i in part], device)).float().cpu().numpy()
        start += len(part)
    if device == 'cuda':
        torch.cuda.empty_cache()
    return out


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def find_temperature(logits, answers):
    """One number that divides every logit so that "90% sure" is right nine times out of ten. Chosen on validation reviews."""
    grid = np.arange(.5, 4, .02)
    y = np.asarray(answers)
    return float(grid[np.argmin([np.logaddexp(0, -(2 * y - 1) * logits / t).mean() for t in grid])])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('model', choices=SETTINGS)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int)
    p.add_argument('--max-len', type=int, default=MAX_LEN)
    p.add_argument('--drop-negations', action='store_true')
    p.add_argument('--short', action='store_true')
    p.add_argument('--save-minutes', type=float, default=5)
    p.add_argument('--try', type=int, dest='steps', help='stop after so many steps, test nothing')
    p.add_argument('--name', help='folder in out/, <model>-<seed> without this option')
    args = p.parse_args()
    s = SETTINGS[args.model] | ({'epochs': args.epochs} if args.epochs else {})
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    name = args.name or f'{args.model}{"-dropped" if args.drop_negations else ""}{"-short" if args.short else ""}-{args.seed}'
    out = Path('out') / name
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'done.csv').exists():
        return print(f'{name} is already trained, {out}/done.csv')

    train, val, test = reviews()
    if args.steps:
        train, val = train[:args.steps * s['batch']], val[:320]
    tok, dev = tokenizer(), phrases('_dev')
    x_train, x_val, x_dev = (encode(t['text'], tok, args.max_len, args.drop_negations) for t in (train, val, dev))
    y_train = torch.tensor(train['positive'].to_numpy(), dtype=torch.float)
    lengths = np.array([len(x) for x in x_train])
    print(f'{len(x_train):,} reviews, {lengths.mean():.0f} pieces on average, {(lengths == args.max_len).mean():.1%} shortened', flush=True)

    torch.manual_seed(args.seed)
    model = build(args.model).to(device)
    plain = [w for n, w in model.named_parameters() if w.ndim < 2]
    decayed = [w for n, w in model.named_parameters() if w.ndim >= 2]
    optimizer = torch.optim.AdamW([{'params': decayed, 'weight_decay': s['decay']}, {'params': plain, 'weight_decay': 0}], lr=s['lr'])
    steps = -(-len(x_train) // s['batch']) + (-(-len(x_train) // (4 * s['batch'])) if args.short else 0)
    total, warm = steps * s['epochs'], int(steps * s['epochs'] * s['warmup'])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: min((i + 1) / max(1, warm), (total - i) / max(1, total - warm)))
    scaler = torch.amp.GradScaler(device, enabled=device == 'cuda')
    print(f'{args.model}, {sum(w.numel() for w in model.parameters()):,} parameters, seed {args.seed}, {s}, {device}, torch {torch.__version__}', flush=True)

    history, at, best, spent, state = [], (0, 0), None, 0., out / 'state.pt'
    if state.exists():
        saved = torch.load(state, map_location=device, weights_only=False)
        for part, key in (model, 'model'), (optimizer, 'optimizer'), (scheduler, 'scheduler'), (scaler, 'scaler'):
            part.load_state_dict(saved[key])
        history, at, best, spent = saved['history'], saved['at'], saved['best'], saved['spent']
        torch.set_rng_state(saved['rng'].cpu())
        del saved
        print(f'Going on from epoch {at[0] + 1}, step {at[1]} of {steps}, {spent / 60:.0f} minutes done', flush=True)

    def save(epoch, step):
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(),
                    'history': history, 'at': (epoch, step), 'best': best, 'spent': spent, 'rng': torch.get_rng_state()}, out / 'state.part')
        os.replace(out / 'state.part', state)

    last = saved_at = time.time()
    for epoch in range(at[0], s['epochs']):
        items, order, loss_sum = x_train, batches(lengths, s['batch'], [args.seed, epoch]), 0.
        if args.short:      # they are cheap to read, so four times as many fit into a batch
            rng = np.random.default_rng([args.seed, epoch, 1])
            parts = [short(x, rng) for x in x_train]
            items = x_train + parts
            order += [part + len(x_train) for part in batches(np.array([len(x) for x in parts]), 4 * s['batch'], [args.seed, epoch, 2])]
            order = [order[i] for i in rng.permutation(len(order))]
        first = at[1] if epoch == at[0] else 0
        model.train()
        for step in range(first, steps):
            part = order[step]
            # A batch with a very long text is read in portions of 8,192 pieces: 64 texts of 512 would need 10 GB at once.
            portions = np.array_split(part, max(1, -(-len(part) * max(len(items[i]) for i in part) // 8192)))
            for portion in portions:
                with torch.autocast('cuda', torch.float16, enabled=device == 'cuda'):
                    loss = nn.functional.binary_cross_entropy_with_logits(model(*collate([items[i] for i in portion], device)), y_train[portion % len(x_train)].to(device))
                    loss = loss * (len(portion) / len(part))
                scaler.scale(loss).backward()
                loss_sum += loss.item()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            now = time.time()
            spent, last = spent + now - last, now
            if (step + 1) % (20 if args.steps else 100) == 0:
                gb = torch.cuda.max_memory_reserved() / 2 ** 30 if device == 'cuda' else 0
                print(f'epoch {epoch + 1} step {step + 1}/{steps}  loss {loss_sum / (step + 1 - first):.4f}  {spent / 60:.1f} min  {gb:.2f} GB', flush=True)
            if now - saved_at > args.save_minutes * 60:
                save(epoch, step + 1)
                saved_at = time.time()
        logits = logits_of(model, x_val, device)
        on_dev = logits_of(model, x_dev, device)
        now = time.time()
        spent, last = spent + now - last, now
        row = {'epoch': epoch + 1, 'train_loss': loss_sum / max(1, steps - first), 'val_acc': ((logits > 0) == val['positive']).mean(),
               'dev_phrases': ((on_dev > 0) == dev['positive']).mean(), 'temperature': find_temperature(logits, val['positive']), 'minutes': spent / 60}
        history.append(row)
        print('  '.join(f'{k} {v:.4g}' for k, v in row.items()), flush=True)
        if best is None or row['val_acc'] > history[best]['val_acc']:
            best = epoch
            torch.save(model.state_dict(), out / 'model.pt')
        save(epoch + 1, 0)
        saved_at = time.time()
    pd.DataFrame(history).round(4).to_csv(out / 'epochs.csv', index=False)
    if args.steps:
        return

    model.load_state_dict(torch.load(out / 'model.pt', map_location=device))
    t = history[best]['temperature']
    save_answers(name, lambda texts: sigmoid(logits_of(model, encode(texts, tok, args.max_len, args.drop_negations), device) / t), test)
    pd.DataFrame([{'model': name.rsplit('-', 1)[0], 'seed': args.seed, 'max_len': args.max_len, **s, 'best_epoch': best + 1, **history[best], 'minutes': spent / 60}]
                 ).round(4).to_csv(out / 'done.csv', index=False)
    state.unlink()
    if device == 'cuda':
        torch._C._cudnn_clear_dropout_state()      # see train.py


if __name__ == '__main__':
    main()
