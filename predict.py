"""Says whether a review is positive. Needs out/model.pt, which train.py writes.

    python predict.py "The film was slow, but the ending made up for it."
"""
import argparse

import torch

from model import LSTM, to_ids, words_of


def load(path):
    saved = torch.load(path, map_location='cpu')
    model = LSTM(len(saved['vocab']))
    model.load_state_dict(saved['weights'])
    return model.eval(), saved['vocab'], set(saved['stop_words'])


@torch.no_grad()
def predict(text, model, vocab, stop_words):
    """Returns the probability that the text is positive, or None if no word is known, and the words the model sees."""
    words = [word for word in words_of(text, stop_words) if word in vocab]
    if not words:
        return None, words
    ids = torch.tensor([to_ids(words_of(text, stop_words), vocab)])
    return torch.sigmoid(model(ids)).item(), words


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('text', nargs='+', help='one or more reviews, each in quotes')
    p.add_argument('--model', default='out/model.pt')
    args = p.parse_args()
    try:
        model = load(args.model)
    except FileNotFoundError:
        p.error(f'{args.model} not found. Run "python train.py" first, it writes this file.')
    for text in args.text:
        probability, words = predict(text, *model)
        answer = 'no answer, the model knows none of these words' if probability is None else \
            f'{"positive" if probability > 0.5 else "negative"}, probability of positive {probability:.4f}'
        print(f'{text}\n  {answer}' + (f'\n  words it read: {" ".join(words)}' if words else ''))


if __name__ == '__main__':
    main()
