"""Turns the fine-tuned DistilBERT into the file the page loads: ONNX, every weight in 8 bits.

    python export.py out/distilbert-0            writes out/release/distilbert-int8.onnx, vocab.txt and distilbert.json
    python export.py out/distilbert-0 --check    also scores that file on the 5,000 test reviews, on the CPU
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from evaluation import reviews, save_answers
from train_new import BASE, MAX_LEN, PAD, REVISION, DistilBert, encode, sigmoid, tokenizer

OUT = Path('out/release')


def to_onnx(model, path, int8=True):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process
    large, ready = path.with_suffix('.large'), path.with_suffix('.ready')
    ids = torch.randint(1000, 2000, (2, 16))
    torch.onnx.export(model.eval().cpu(), (ids, torch.ones_like(ids)), large, input_names=['ids', 'mask'], output_names=['logit'], opset_version=17,
                      dynamic_axes={'ids': {0: 'texts', 1: 'pieces'}, 'mask': {0: 'texts', 1: 'pieces'}, 'logit': {0: 'texts'}}, dynamo=False)
    if not int8:
        return large.replace(path)
    quant_pre_process(large, ready, skip_symbolic_shape=True)
    # Seven bits of eight: with all eight some processors overflow and give other answers than the rest.
    quantize_dynamic(ready, path, weight_type=QuantType.QInt8, reduce_range=True)
    large.unlink()
    ready.unlink()


class Onnx:
    """The exported file, read the way the page reads it."""
    def __init__(self, path, threads=0):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
        self.tok = tokenizer()

    def logits(self, texts, progress=0):
        return self.read(encode(texts, self.tok), progress=progress)

    def read(self, items, size=8, progress=0):
        order, out = np.argsort([len(x) for x in items], kind='stable'), np.empty(len(items))
        for start in range(0, len(order), size):
            part = order[start:start + size]
            ids = np.full((len(part), max(len(items[i]) for i in part)), PAD, dtype=np.int64)
            for row, i in zip(ids, part):
                row[:len(items[i])] = items[i]
            out[part] = self.session.run(None, {'ids': ids, 'mask': (ids != PAD).astype(np.int64)})[0].reshape(-1)
            if progress and start % (size * progress) == 0:
                print(f'{start}/{len(order)}', flush=True)
        return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('folder', type=Path)
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    import pandas as pd
    from huggingface_hub import hf_hub_download

    done = pd.read_csv(args.folder / 'done.csv').iloc[0]
    model = DistilBert()
    model.load_state_dict(torch.load(args.folder / 'model.pt', map_location='cpu'))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'distilbert-int8.onnx'
    to_onnx(model, path)
    shutil.copyfile(hf_hub_download(BASE, 'vocab.txt', revision=REVISION), OUT / 'vocab.txt')
    (OUT / 'distilbert.json').write_text(json.dumps({
        'temperature': round(float(done['temperature']), 2), 'maxLength': MAX_LEN, 'training': args.folder.name, 'bytes': path.stat().st_size,
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}, indent=1) + '\n', 'utf-8', newline='\n')
    print(f'{path}: {path.stat().st_size / 1e6:.1f} MB')
    if args.check:
        onnx, t = Onnx(path), float(done['temperature'])
        save_answers('distilbert-int8', lambda texts: sigmoid(onnx.logits(texts, progress=50) / t), reviews()[2])


if __name__ == '__main__':
    main()
