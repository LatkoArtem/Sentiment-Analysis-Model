"""python -m unittest -v test_demo        The page: its JavaScript against Python, and the files that are shipped. Needs Node."""
import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import evaluation
import linear

HERE = Path(__file__).parent
NODE = """
import fs from 'node:fs'
import { LinearModel, WordPiece, linearWords, sentences } from './demo/models.js'
let text = ''
for await (const part of process.stdin) text += part
const { texts, vocab } = JSON.parse(text)
const m = new LinearModel(JSON.parse(fs.readFileSync('demo/linear.json', 'utf8')))
const w = vocab && new WordPiece(fs.readFileSync(vocab, 'utf8'))
console.log(JSON.stringify(texts.map(text => ({ ...m.read(text), bias: m.bias, split: linearWords(text).map(x => x.word),
  sentences: sentences(text).map(s => text.slice(s.start, s.end)), ids: w && w.input(text).ids }))))
"""
HARD = ["I didn't like it, it’s NOT good", 'One<br /><br />two. Café naïve İstanbul façade', 'No. 1 of 10: 8/10!!! (really?) "yes"…', 'a\tb\nc\r\nd', '',
        '   ', 'не добре, але good', 'x' * 120 + ' end', 'emoji 🎬 and 電影 film', "rock'n'roll 'quoted' don't-stop o'clock", 'It was ﬁne ½ price\u200b zero', 'not not not not bad']


def javascript(texts, vocab=None):
    run = subprocess.run(['node', '--input-type=module', '-e', NODE], input=json.dumps({'texts': texts, 'vocab': vocab}), capture_output=True, text=True, encoding='utf-8', cwd=HERE)
    assert run.returncode == 0, f'node exited with {run.returncode}: {run.stderr}'
    return json.loads(run.stdout)


def texts():
    return HARD + evaluation.phrases()['text'].tolist() + [e['text'] for e in evaluation.examples()]


class LinearInTheBrowser(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.texts, cls.model = texts(), linear.Linear()
        cls.got = javascript(cls.texts)

    def test_same_words_and_same_answers(self):
        for text, got in zip(self.texts, self.got):
            self.assertEqual(got['split'], linear.words_of(text), text)
            self.assertAlmostEqual(got['logit'], self.model.logit(text), places=9, msg=text)

    def test_shares_of_the_words_add_up(self):
        for text, got in zip(self.texts, self.got):
            self.assertAlmostEqual(got['bias'] + sum(w['effect'] for w in got['words']), got['logit'], places=9, msg=text)

    def test_words_are_marked_at_their_place(self):
        for text, got in zip(self.texts, self.got):
            for w in got['words']:
                if text.isascii():      # places are counted in UTF-16 in JavaScript, an emoji takes two
                    self.assertEqual(text[w['start']:w['end']].lower(), w['word'])

    def test_not_is_kept(self):
        good, bad = javascript(['I would recommend it.', 'I would not recommend it.'])
        self.assertGreater(good['logit'], bad['logit'] + 1)


class Sentences(unittest.TestCase):
    def test_places(self):
        cases = {'One. Two! Three?': ['One.', 'Two!', 'Three?'], 'It cost $3.50 to see. Fine.': ['It cost $3.50 to see.', 'Fine.'], 'Mr. Smith is in it. He is good.': ['Mr. Smith is in it.', 'He is good.'],
                 'He said "Go." She went.': ['He said "Go."', 'She went.'], 'first line\nsecond line': ['first line', 'second line'], 'Is it good? No. Skip it.': ['Is it good?', 'No.', 'Skip it.'],
                 'Wait... what is this': ['Wait... what is this'], '...': []}
        for (text, expected), got in zip(cases.items(), javascript(list(cases))):
            self.assertEqual(got['sentences'], expected, text)

    def test_nothing_is_lost(self):
        for e, got in zip(evaluation.examples(), javascript([e['text'] for e in evaluation.examples()])):
            self.assertEqual(' '.join(got['sentences']), e['text'])


class PiecesOfWords(unittest.TestCase):
    """The tokenizer of demo/models.js against the library, on the vocabulary of DistilBERT."""
    def test_same_numbers(self):
        try:
            from huggingface_hub import hf_hub_download
            from train_new import BASE, REVISION, encode, tokenizer
            vocab = hf_hub_download(BASE, 'vocab.txt', revision=REVISION)
        except Exception as error:      # no network: the rest of the page can still be tested
            self.skipTest(f'the vocabulary is not here: {error}')
        long = ' '.join(['The film goes on and on, unbelievably so.'] * 90)
        some = texts() + [long]
        for text, ours, theirs in zip(some, javascript(some, vocab), encode(some, tokenizer())):
            self.assertEqual(ours['ids'], theirs.tolist(), text[:80])
        self.assertEqual(len(ours['ids']), 512)


class Export(unittest.TestCase):
    """export.py on a DistilBERT of the same shape but tiny and untrained: the file must answer like PyTorch."""
    def test_onnx_answers_like_torch(self):
        import torch
        from transformers import DistilBertConfig
        import export
        from train_new import CLS, DistilBert, SEP, logits_of
        torch.manual_seed(3)
        model = DistilBert(DistilBertConfig(vocab_size=30522, dim=64, n_layers=2, n_heads=2, hidden_dim=128, num_labels=1)).eval()
        rng = np.random.default_rng(0)
        items = [np.array([CLS, *rng.integers(1000, 3000, n), SEP]) for n in (1, 5, 5, 40, 130)]      # short and long
        expected = logits_of(model, items, 'cpu')
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            for int8, off in ((False, 1e-4), (True, .05)):
                path = Path(folder) / f'{int8}.onnx'
                export.to_onnx(model, path, int8)
                onnx = export.Onnx.__new__(export.Onnx)
                import onnxruntime
                onnx.session = onnxruntime.InferenceSession(str(path), providers=['CPUExecutionProvider'])
                np.testing.assert_allclose(onnx.read(items), expected, atol=off, err_msg=f'int8 {int8}')
                del onnx
            import onnx
            left = [t.name for t in onnx.load(path).graph.initializer if t.data_type == onnx.TensorProto.FLOAT and np.prod(t.dims) > 1000]
            self.assertEqual(left, [], 'tables of weights still in 32 bits')


class ShippedModel(unittest.TestCase):
    """The file from the release, run by Node with the runtime of the page, against the answers recorded in Python."""
    @unittest.skipUnless((HERE / 'demo/model/distilbert-int8.onnx').exists(), 'python demo_files.py fetches the model when the release is there')
    def test_same_answers_as_recorded(self):
        run = subprocess.run(['node', '--input-type=module', '-e', """
          import fs from 'node:fs'
          import * as ort from './demo/vendor/ort.wasm.min.mjs'
          import { WordPiece, positive } from './demo/models.js'
          ort.env.wasm.numThreads = 1
          ort.env.wasm.wasmPaths = new URL('./demo/vendor/', `file://${process.cwd().replaceAll('\\\\', '/').replace(/^(?=[A-Z]:)/, '/')}/`).href
          const { temperature } = JSON.parse(fs.readFileSync('demo/model/distilbert.json', 'utf8'))
          const pieces = new WordPiece(fs.readFileSync('demo/model/vocab.txt', 'utf8'))
          const session = await ort.InferenceSession.create(new Uint8Array(fs.readFileSync('demo/model/distilbert-int8.onnx')))
          const out = []
          for (const { text } of JSON.parse(fs.readFileSync('demo/compare.json', 'utf8')).phrases) out.push((await positive(ort, session, [pieces.input(text)], temperature))[0])
          console.log(JSON.stringify(out))"""], capture_output=True, text=True, encoding='utf-8', cwd=HERE)
        self.assertEqual(run.returncode, 0, run.stderr[-500:])
        # The two engines round a few numbers in another way, and on some phrases that moves the answer by a few points.
        off = np.abs(np.array(json.loads(run.stdout)) - pd.read_csv(evaluation.RESULTS / 'phrases.csv')['distilbert-int8'])
        self.assertLess(off.median(), .01)
        self.assertLess(off.max(), .1)


class Results(unittest.TestCase):
    """The numbers of the page and the tables are worked out from the saved answers, so nobody can type them in."""
    def test_test_was_not_changed(self):
        neg, dev, test = evaluation.phrases(), evaluation.phrases('_dev'), pd.read_csv(evaluation.LIST)
        self.assertEqual((len(test), test['sha1'].nunique() > 4980, int(test['copy'].sum())), (5000, True, 70))
        self.assertTrue((neg.groupby('pair')['positive'].agg(['sum', 'size']) == [1, 2]).all().all())
        self.assertFalse(set(neg['text']) & set(dev['text']))

    def test_metrics_follow_from_the_answers(self):
        table = pd.read_csv(evaluation.RESULTS / 'metrics.csv').set_index('model')
        on_reviews, on_phrases = (pd.read_csv(evaluation.RESULTS / f'{part}.csv') for part in ('reviews', 'phrases'))
        for name, row in table.iterrows():
            runs = [name] if name in on_reviews else [c for c in on_reviews if re.fullmatch(re.escape(name.removesuffix(', average')) + r'-\d+', c)]
            got = evaluation.score(on_reviews[runs], on_phrases[runs])
            np.testing.assert_allclose([got[k] for k in table], row, atol=2e-4, err_msg=name)

    def test_described_mistakes_are_the_most_confident_ones(self):
        test, p = pd.read_csv(evaluation.LIST), pd.read_csv(evaluation.RESULTS / 'reviews.csv')['distilbert-int8']
        wrong = test[((p > .5) != test['positive']) & (test['copy'] == 0)].assign(sure=np.maximum(p, 1 - p)).nlargest(20, 'sure')
        described = pd.read_csv(evaluation.RESULTS / 'mistakes.csv')
        self.assertEqual(described['row'].tolist(), wrong['row'].tolist())
        self.assertEqual(described['label'].tolist(), wrong['positive'].map({1: 'positive', 0: 'negative'}).tolist())

    def test_page_shows_them(self):
        page = json.loads((HERE / 'demo/compare.json').read_text('utf-8'))
        table = pd.read_csv(evaluation.RESULTS / 'metrics.csv').set_index('model')
        for key, name in {'first': 'first, average', 'linear': 'linear', 'network': 'network, average', 'distilbert': 'distilbert-int8'}.items():
            shown = page['models'][key]
            np.testing.assert_allclose([shown['reviews'], shown['phrases'], shown['pairs']], table.loc[name, ['reviews_without_copies', 'phrases', 'pairs']].astype(float), atol=2e-4)
        self.assertEqual([p['text'] for p in page['phrases']], evaluation.phrases()['text'].tolist())

    def test_both_languages_say_the_same_things(self):
        run = subprocess.run(['node', '--input-type=module', '-e', """import { TEXT } from './demo/text.js'
          const shape = x => typeof x === 'object' ? Object.fromEntries(Object.entries(x).map(([k, v]) => [k, shape(v)])) : typeof x
          console.log(JSON.stringify([shape(TEXT.en), shape(TEXT.uk)]))"""], capture_output=True, text=True, encoding='utf-8', cwd=HERE)
        en, uk = json.loads(run.stdout)
        self.assertEqual(en, uk)


if __name__ == '__main__':
    unittest.main()
