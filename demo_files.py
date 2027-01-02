"""Fetches the large files of the page, which are not in the repository: DistilBERT from the release and the runtime that runs it.

    python demo_files.py                fills demo/model/ and demo/vendor/, then: python -m http.server 4185 --directory demo
    python demo_files.py --model DIR    takes the model from DIR (out/release after export.py) and not from the release

If there is no release yet, it says so and ends well: the page then answers with the linear model.
"""
import argparse
import hashlib
import json
import shutil
import urllib.error
import urllib.request
from pathlib import Path

RELEASE = 'https://github.com/LatkoArtem/Sentiment-Analysis-Model/releases/download/distilbert-v1/'
MODEL = ['distilbert-int8.onnx', 'vocab.txt', 'distilbert.json']
RUNTIME = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/'
# The two modules are saved as .js: on Windows, Python serves .mjs as plain text, and a browser does not run a module of that type.
HASHES = {
    'ort.wasm.min.mjs': 'c21d9c326d453a4a61398270c804d5979e118540597cb0c07f7b3d64e6098234',
    'ort-wasm-simd-threaded.mjs': '30ed0b5cd1182ede931fea448afb567d4dc705ec957af09f108a2be5f770dac3',
    'ort-wasm-simd-threaded.wasm': '4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d',
}
DEMO = Path(__file__).parent / 'demo'


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def fetch(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    with urllib.request.urlopen(url, timeout=120) as answer, open(part, 'wb') as f:
        shutil.copyfileobj(answer, f)
    part.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', type=Path)
    args = p.parse_args()
    for name, expected in HASHES.items():
        path = DEMO / 'vendor' / name.replace('.mjs', '.js')
        if not path.exists() or digest(path) != expected:
            fetch(RUNTIME + name, path)
        if digest(path) != expected:
            path.unlink()
            raise SystemExit(f'{name} is not the file this page was tested with')
    try:
        for name in MODEL:
            if args.model:
                (DEMO / 'model').mkdir(exist_ok=True)
                shutil.copyfile(args.model / name, DEMO / 'model' / name)
            else:
                fetch(RELEASE + name, DEMO / 'model' / name)
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
        shutil.rmtree(DEMO / 'model', ignore_errors=True)
        return print('The release with DistilBERT is not there yet. The page will answer with the linear model.')
    about = json.loads((DEMO / 'model' / 'distilbert.json').read_text('utf-8'))
    if digest(DEMO / 'model' / MODEL[0]) != about['sha256']:
        raise SystemExit('The model does not match distilbert.json')
    print('The page has everything.')


if __name__ == '__main__':
    main()
