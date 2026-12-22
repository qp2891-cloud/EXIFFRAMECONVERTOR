"""Aperture World Portrait HD — One-Command Local Demo Launcher (Phase 10).

Launches cleanly on localhost (127.0.0.1 ONLY, zero cloud transfer):
  1. Main Web App (COOP/COEP enabled): http://127.0.0.1:8765/index.html
  2. Blind Comparison Viewer:          http://127.0.0.1:8765/tools/comparison_viewer.html
     (serves /viewer-data/ from --viewer-data or default scratch path if present)
  3. Optional Local GPU Backend:       http://127.0.0.1:8799
     (auto-started when ONNX models exist; skip with --no-gpu-backend to test 100% browser standalone)

Usage:
  python tools/run_local_demo.py
  python tools/run_local_demo.py --no-gpu-backend
  python tools/run_local_demo.py --viewer-data <path> --models-dir <path>
"""
from __future__ import annotations
import argparse, http.server, mimetypes, os, pathlib, signal, subprocess, sys, threading, time, urllib.parse

REPO = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_VIEWER_DATA = pathlib.Path(r'C:\Users\qp903\.gemini\antigravity\brain\ccdb0e34-be41-4c88-bb59-4c435f552e5a\scratch\phase10_eval\viewer_data')
DEFAULT_MODELS_DIR = pathlib.Path(r'C:\Users\qp903\.gemini\antigravity\brain\ccdb0e34-be41-4c88-bb59-4c435f552e5a\scratch\phase3_models')

mimetypes.add_type('application/javascript', '.js')
mimetypes.add_type('application/javascript', '.mjs')
mimetypes.add_type('application/wasm', '.wasm')
mimetypes.add_type('application/octet-stream', '.onnx')

def make_handler(root_dir: pathlib.Path, viewer_data_dir: pathlib.Path | None):
    class DemoHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(root_dir), **kwargs)

        def end_headers(self):
            self.send_header('Cross-Origin-Opener-Policy', 'same-origin')
            self.send_header('Cross-Origin-Embedder-Policy', 'require-corp')
            self.send_header('Cross-Origin-Resource-Policy', 'cross-origin')
            self.send_header('Cache-Control', 'no-store')
            super().end_headers()

        def translate_path(self, path):
            parsed = urllib.parse.unquote(urllib.parse.urlparse(path).path)
            if viewer_data_dir is not None and parsed.startswith('/viewer-data/'):
                rel = parsed[len('/viewer-data/'):].lstrip('/')
                target = (viewer_data_dir / rel).resolve()
                try:
                    target.relative_to(viewer_data_dir.resolve())
                    return str(target)
                except ValueError:
                    return str(viewer_data_dir / '__denied__')
            return super().translate_path(path)

        def log_message(self, fmt, *args):
            pass

    return DemoHandler

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--gpu-port', type=int, default=8799)
    ap.add_argument('--viewer-data', default=str(DEFAULT_VIEWER_DATA))
    ap.add_argument('--models-dir', default=str(DEFAULT_MODELS_DIR))
    ap.add_argument('--no-gpu-backend', action='store_true')
    ap.add_argument('--allow-research-models', action='store_true')
    args = ap.parse_args()

    vd = pathlib.Path(args.viewer_data)
    vd_opt = vd if vd.exists() else None
    md = pathlib.Path(args.models_dir)

    gpu_proc = None
    if not args.no_gpu_backend and md.exists():
        cmd = [sys.executable, str(REPO / 'tools' / 'local_hq_backend.py'), '--models-dir', str(md), '--port', str(args.gpu_port)]
        if args.allow_research_models:
            cmd.append('--allow-research-models')
        gpu_proc = subprocess.Popen(cmd)
        time.sleep(0.6)
    elif args.no_gpu_backend:
        print('GPU backend skipped (--no-gpu-backend): running 100% browser standalone mode.', flush=True)
    else:
        print(f'Models dir not found ({md}): running 100% browser standalone mode.', flush=True)

    srv = http.server.ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(REPO, vd_opt))
    print('', flush=True)
    print('=== Aperture World Portrait HD Local Demo ===', flush=True)
    print(f'  Main Web App:       http://127.0.0.1:{args.port}/index.html', flush=True)
    print(f'  Comparison Viewer:  http://127.0.0.1:{args.port}/tools/comparison_viewer.html', flush=True)
    print(f'  Viewer Data Mount:  {vd_opt if vd_opt else "(not found)"}', flush=True)
    print(f'  Local GPU Backend:  {"http://127.0.0.1:" + str(args.gpu_port) if gpu_proc else "OFF (browser standalone)"}', flush=True)
    print('Press Ctrl+C to stop.', flush=True)

    def cleanup(*_):
        if gpu_proc and gpu_proc.poll() is None:
            gpu_proc.terminate()
        srv.shutdown()

    signal.signal(signal.SIGINT, cleanup)
    try:
        srv.serve_forever()
    finally:
        if gpu_proc and gpu_proc.poll() is None:
            gpu_proc.terminate()
            try: gpu_proc.wait(timeout=3)
            except Exception: gpu_proc.kill()

if __name__ == '__main__':
    main()
