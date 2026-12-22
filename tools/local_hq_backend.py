"""Aperture World Portrait HD — Optional Local High-Quality Generative Restoration Backend Prototype (Strategy C).

Strictly localhost-only (127.0.0.1:8799), zero cloud uploads, zero external API calls.
Browser standalone mode remains 100% independent when this optional server is NOT running.

Endpoints:
  GET  /health         -> { ok, backend, models: [...], device }
  POST /restore_face   -> accepts JSON { image_b64 (512x512 aligned PNG/JPEG), model: "rfpp_fp16w" | "rfpp_int8w" }
                          returns JSON { ok, model, ms, image_b64 (512x512 PNG), estimated_detail: true }

Usage:
  python tools/local_hq_backend.py --models-dir <dir_with_onnx> --port 8799
"""
from __future__ import annotations
import argparse, base64, http.server, io, json, pathlib, time
import numpy as np
from PIL import Image

try:
    import onnxruntime as ort
except ImportError:
    raise SystemExit('Install onnxruntime first: pip install onnxruntime pillow numpy')

ALLOWED_MODELS = {
    'rfpp_fp16w': 'restoreformer_pp_fp16w.onnx',
    'rfpp_int8w': 'restoreformer_pp_int8w.onnx',
}

class LocalHQState:
    def __init__(self, models_dir: pathlib.Path):
        self.models_dir = models_dir
        self.sessions = {}
        self.available = {}
        ort.set_default_logger_severity(4)
        for key, fname in ALLOWED_MODELS.items():
            # Search directly or inside restoreformer_pp subfolder
            for cand in (models_dir / fname, models_dir / 'restoreformer_pp' / fname):
                if cand.exists():
                    self.available[key] = cand
                    break

    def get_session(self, model_key: str):
        if model_key in self.sessions:
            return self.sessions[model_key]
        fp = self.available.get(model_key)
        if not fp:
            raise FileNotFoundError(f'Model not found locally: {model_key}')
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess = ort.InferenceSession(str(fp), sess_options=so, providers=['CPUExecutionProvider'])
        self.sessions[model_key] = sess
        return sess

    def restore_face_512(self, img_b64: str, model_key: str = 'rfpp_int8w'):
        if model_key not in self.available:
            model_key = next(iter(self.available.keys()), '')
        if not model_key:
            raise FileNotFoundError('No commercial-safe RestoreFormer++ ONNX found in models_dir')
        raw = base64.b64decode(img_b64.split(',', 1)[-1])
        im = Image.open(io.BytesIO(raw)).convert('RGB')
        if im.size != (512, 512):
            im = im.resize((512, 512), Image.BICUBIC)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        nchw = np.transpose(arr * 2.0 - 1.0, (2, 0, 1))[None, ...]
        sess = self.get_session(model_key)
        t0 = time.perf_counter()
        out = sess.run(None, {sess.get_inputs()[0].name: nchw})[0]
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        hwc = np.transpose(out[0], (1, 2, 0))
        u8 = np.clip((hwc * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(u8, mode='RGB').save(buf, format='PNG')
        out_b64 = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')
        return {'ok': True, 'model': model_key, 'ms': ms, 'image_b64': out_b64, 'estimated_detail': True}

STATE: LocalHQState | None = None

class Handler(http.server.BaseHTTPRequestHandler):
    def _cors(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')

    def _json(self, code: int, obj: dict):
        b = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self._cors()
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        if self.path == '/health':
            self._json(200, {
                'ok': True,
                'backend': 'aperture-local-hq-v1',
                'device': 'local-onnx-cpu',
                'models': sorted(STATE.available.keys()) if STATE else [],
                'privacy': '100% localhost (127.0.0.1 only — zero cloud transfer)',
                'license': 'RestoreFormer++ Apache-2.0 only'
            })
            return
        self._json(404, {'ok': False, 'error': 'not found'})

    def do_POST(self):
        if self.path != '/restore_face':
            self._json(404, {'ok': False, 'error': 'not found'})
            return
        try:
            ln = int(self.headers.get('Content-Length', '0') or 0)
            body = json.loads(self.rfile.read(ln).decode('utf-8'))
            img_b64 = body.get('image_b64', '')
            model_key = body.get('model', 'rfpp_int8w')
            if not img_b64:
                self._json(400, {'ok': False, 'error': 'missing image_b64'})
                return
            res = STATE.restore_face_512(img_b64, model_key)
            self._json(200, res)
        except Exception as e:
            self._json(500, {'ok': False, 'error': str(e)})

    def log_message(self, fmt, *args):
        pass

def main():
    global STATE
    ap = argparse.ArgumentParser()
    ap.add_argument('--models-dir', default='./ai-models/optional')
    ap.add_argument('--port', type=int, default=8799)
    args = ap.parse_args()
    STATE = LocalHQState(pathlib.Path(args.models_dir))
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print(f'Aperture Local HQ Backend running at http://127.0.0.1:{args.port} | models={sorted(STATE.available.keys())}', flush=True)
    srv.serve_forever()

if __name__ == '__main__':
    main()
