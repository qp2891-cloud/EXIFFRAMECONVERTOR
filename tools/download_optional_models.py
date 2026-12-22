"""Reproducible helper to download verified commercial-safe optional Phase 2 ONNX models
into ./ai-models/optional/ (gitignored, never auto-uploaded to R2).

Models:
  - realesrgan_x4plus_fp16.onnx (33.8 MB, BSD-3-Clause, WebGPU verified 368ms/tile)
  - fbcnn_color.onnx            (143.9 MB, Apache-2.0, WebGPU verified 605ms/tile)
  - nafnet_fp16.onnx            (75.8 MB, MIT, WASM-forced 1.15s/tile, +2.89 dB motion deblur)
  - scunet_c25_fp16.onnx        (40.3 MB, Apache-2.0, WASM-forced 5.5s/tile, 32.97 dB denoise)

Usage:
  python tools/download_optional_models.py --dest ./ai-models/optional
"""
from __future__ import annotations
import argparse, pathlib, sys

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    print('Install huggingface_hub first: pip install huggingface_hub', file=sys.stderr)
    raise SystemExit(1)

OPTIONAL_MANIFEST = [
    {
        'id': 'realesrgan-x4plus-fp16',
        'filename': 'realesrgan_x4plus_fp16.onnx',
        'repo': 'qualcomm/Real-ESRGAN-x4plus',
        'note': 'Convert FP32 source real-esrgan-x4plus-128.onnx to FP16 via onnxconverter_common (keep_io_types=True). License: BSD-3-Clause.',
    },
    {
        'id': 'fbcnn-color',
        'filename': 'fbcnn_color.onnx',
        'repo': 'onnx-community/fbcnn_color',
        'remote_file': 'onnx/fbcnn_color.onnx',
        'note': 'Apache-2.0, natively internally FP16, WebGPU verified.',
    },
    {
        'id': 'nafnet-gopro-fp16',
        'filename': 'nafnet_fp16.onnx',
        'repo': 'tomfl/obscura-models',
        'remote_file': 'nafnet_fp16.onnx',
        'note': 'MIT, force WASM EP in browser to avoid WebGPU FP16 overflow.',
    },
    {
        'id': 'scunet-c25-fp16',
        'filename': 'scunet_c25_fp16.onnx',
        'repo': 'cszn/SCUNet',
        'note': 'Convert SCUNet-color-25 ONNX to FP16 (keep_io_types=True). Apache-2.0, force WASM EP in browser.',
    },
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dest', default='./ai-models/optional')
    ap.add_argument('--list', action='store_true')
    args = ap.parse_args()
    if args.list:
        for m in OPTIONAL_MANIFEST:
            print(f"{m['id']:24s} -> {m['filename']:30s} ({m['repo']}) | {m['note']}")
        return
    dest = pathlib.Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    for m in OPTIONAL_MANIFEST:
        out_fp = dest / m['filename']
        if out_fp.exists():
            print(f"[SKIP] {out_fp} already exists ({out_fp.stat().st_size/1e6:.1f} MB)")
            continue
        rf = m.get('remote_file')
        if not rf:
            print(f"[MANUAL] {m['id']}: {m['note']}")
            continue
        print(f"[GET] {m['repo']} :: {rf} -> {out_fp}")
        downloaded = hf_hub_download(repo_id=m['repo'], filename=rf, local_dir=str(dest / '_tmp'))
        pathlib.Path(downloaded).replace(out_fp)
        print(f"[OK] {out_fp} ({out_fp.stat().st_size/1e6:.1f} MB)")

if __name__ == '__main__':
    main()
