"""
So sánh cách tiền xử lý ảnh trước VietOCR (kênh màu x kiểu resize) trên ảnh dòng chữ đã có nhãn.
Không sửa gì trong service. Chạy từ thư mục gốc của dự án, trên máy có model/vietocr/*.onnx:

    python tools/eval_rec.py train_data/real_pilot/annotation.txt [annotation khác ...]
"""
import argparse
import sys
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from vietocrOnnxModule.model.vocab import Vocab  # noqa: E402
from vietocrOnnxModule.tool.translate import process_input, resize, translate_onnx  # noqa: E402

SIZE = (32, 32, 512)  # image_height, image_min_width, image_max_width trong base.yml


def pil_input(img):
    new_w, height = resize(img.shape[1], img.shape[0], *SIZE)
    out = np.asarray(Image.fromarray(img).resize((new_w, height), Image.Resampling.LANCZOS))
    return (out.transpose(2, 0, 1)[None] / 255.0).astype(np.float32)


def swap(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


VARIANTS = {
    'BGR + cv2 (service)': lambda img: process_input(swap(img), *SIZE),
    'RGB + cv2': lambda img: process_input(img, *SIZE),
    'BGR + PIL': lambda img: pil_input(swap(img)),
    'RGB + PIL (lúc train)': pil_input,
}


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def load_samples(paths):
    samples = []
    for path in paths:
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            if line.strip():
                name, text = line.split('\t', 1)
                samples.append((path.parent / name, unicodedata.normalize('NFC', text.strip())))
    return samples


def load_recognizer(model_dir):
    import onnxruntime as ort
    providers = [p for p in ('CUDAExecutionProvider', 'CPUExecutionProvider') if p in ort.get_available_providers()]
    session = tuple(ort.InferenceSession(str(model_dir / f'my_{part}.onnx'), providers=providers)
                    for part in ('cnn', 'encoder', 'decoder'))
    config = yaml.safe_load((ROOT / 'src/vietocrOnnxModule/config/base.yml').read_text(encoding='utf-8'))
    vocab = Vocab(config['vocab'])
    return lambda tensor: vocab.decode(translate_onnx(tensor, session)[0].tolist())


def evaluate(samples, recognize, workers=4):
    def run(sample):
        img = np.asarray(Image.open(sample[0]).convert('RGB'))
        return [unicodedata.normalize('NFC', recognize(prepare(img)).strip()) for prepare in VARIANTS.values()]
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(run, samples))


def report(samples, results):
    chars = sum(len(text) for _, text in samples)
    print(f'{len(samples)} dòng, {chars} ký tự\n')
    print(f"{'Cách xử lý':<24}{'Đúng cả dòng':>16}{'Ký tự sai':>12}")
    for v, name in enumerate(VARIANTS):
        right = sum(r[v] == text for r, (_, text) in zip(results, samples))
        errors = sum(edit_distance(r[v], text) for r, (_, text) in zip(results, samples))
        print(f'{name:<24}{right:>7}/{len(samples)} {right / len(samples):>6.1%}{errors / chars:>12.2%}')

    # Tên file dạng <số>_<trường>.png hoặc <split>_<số>_<trường>.jpg.
    fields = defaultdict(list)
    for result, (path, text) in zip(results, samples):
        fields[path.stem.split('_', 2 if path.stem.startswith(('train_', 'val_')) else 1)[-1]].append((result, text))
    print('\nSố dòng đúng theo trường (thứ tự cột như bảng trên)')
    for field, items in sorted(fields.items()):
        print(f'  {field:<12}' + ''.join(f'{sum(r[v] == t for r, t in items):>6}' for v in range(len(VARIANTS)))
              + f'   / {len(items)}')

    print('\nDòng có ít nhất một cách đọc sai')
    for result, (path, text) in zip(results, samples):
        if any(r != text for r in result):
            print(f'  {path.name}\n    đúng: {text}')
            for name, r in zip(VARIANTS, result):
                print(f"    {'ok  ' if r == text else 'SAI '}{name}: {r}")


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('annotations', type=Path, nargs='+')
    ap.add_argument('--model-dir', type=Path, default=ROOT / 'model/vietocr')
    args = ap.parse_args()
    samples = load_samples(args.annotations)
    if not samples:
        sys.exit('Không có dòng nào trong file nhãn.')
    report(samples, evaluate(samples, load_recognizer(args.model_dir)))


if __name__ == '__main__':
    main()
