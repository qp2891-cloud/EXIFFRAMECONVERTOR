/* Aperture World Portrait HD — WebGL2 Fragment Shader Compositor
 * Real-time GPU (<16ms interactive slider) YCrCb AI fusion + isotropic DoG/Scharr +
 * 11-region masked portrait detail + HLF skin preservation + glasses protection.
 * Automatically falls back cleanly to AWEngine.PortraitDetail (CPU) if WebGL2 is unavailable or context is lost.
 *
 * Exposes globalThis.AWEngine.GpuCompositor
 */
(function (root) {
  'use strict';

  const AW = (root.AWEngine = root.AWEngine || {});

  const VERT_SRC = `#version 300 es
  in vec2 aPos;
  out vec2 vUv;
  void main() {
    vUv = aPos * 0.5 + 0.5;
    gl_Position = vec4(aPos, 0.0, 1.0);
  }`;

  const FUSE_FRAG_SRC = `#version 300 es
  precision highp float;
  in vec2 vUv;
  out vec4 fragColor;

  uniform sampler2D uOrig;
  uniform sampler2D uNr;
  uniform sampler2D uHd;
  uniform sampler2D uMaskMain; // R=skin, G=hair, B=bg, A=glasses/acc
  uniform sampler2D uMaskAux;  // R=clothes, G=eye, B=brow, A=lip
  uniform float uHasNr;
  uniform float uHasHd;
  uniform float uHasMask;
  uniform float uBgD;
  uniform float uFgD;
  uniform float uHdAmt;
  uniform float uChromaBoost;
  uniform float uGlassesProt;
  uniform float uIsLowRes;
  uniform float uMode;

  vec3 toYCbCr(vec3 c) {
    float y  = 0.299 * c.r + 0.587 * c.g + 0.114 * c.b;
    float cb = -0.168736 * c.r - 0.331264 * c.g + 0.5 * c.b;
    float cr = 0.5 * c.r - 0.418688 * c.g - 0.081312 * c.b;
    return vec3(y, cb, cr);
  }
  vec3 toRGB(vec3 ycc) {
    return clamp(vec3(
      ycc.x + 1.402 * ycc.z,
      ycc.x - 0.344136 * ycc.y - 0.714136 * ycc.z,
      ycc.x + 1.772 * ycc.y
    ), 0.0, 1.0);
  }

  void main() {
    vec4 o4 = texture(uOrig, vUv);
    vec3 oYcc = toYCbCr(o4.rgb);
    vec3 nYcc = uHasNr > 0.5 ? toYCbCr(texture(uNr, vUv).rgb) : oYcc;
    vec3 hYcc = uHasHd > 0.5 ? toYCbCr(texture(uHd, vUv).rgb) : nYcc;

    vec4 mMain = uHasMask > 0.5 ? texture(uMaskMain, vUv) : vec4(0.0);
    vec4 mAux  = uHasMask > 0.5 ? texture(uMaskAux, vUv)  : vec4(0.0);
    float wSkin = mMain.r, wHair = mMain.g, wBg = mMain.b, wAcc = mMain.a;
    float wEye = mAux.g, wBrow = mAux.b, wLip = mAux.a;
    float fg = clamp(1.0 - wBg, 0.0, 1.0);

    float effD = uHasMask > 0.5 ? mix(uBgD, uFgD, fg) : uBgD;
    float effH = uHdAmt;

    if (wEye > 0.1) {
      float dCap = uIsLowRes > 0.5 ? 0.12 : 0.55;
      float hCap = uIsLowRes > 0.5 ? 0.0  : 0.25;
      effD = mix(effD, effD * dCap, wEye);
      effH = mix(effH, effH * hCap, wEye);
    } else if (wBrow > 0.1) {
      float dCap = uIsLowRes > 0.5 ? 0.22 : 0.62;
      float hCap = uIsLowRes > 0.5 ? 0.15 : 0.58;
      effD = mix(effD, effD * dCap, wBrow);
      effH = mix(effH, effH * hCap, wBrow);
    } else if (wLip > 0.1 && uIsLowRes > 0.5) {
      effD = mix(effD, effD * 0.35, wLip);
      effH = mix(effH, effH * 0.28, wLip);
    } else if (uHasMask > 0.5) {
      if (uIsLowRes > 0.5) {
        effD = clamp(effD * (1.0 - wHair * 0.62 + wBg * 0.12), 0.0, 1.0);
        effH = clamp(effH * (1.0 - wHair * 0.72 - wSkin * 0.35 - wBg * 0.20), 0.0, 1.0);
      } else if (uMode < 0.5) {
        effH = clamp(effH * (1.0 + wHair * 0.18 - wBg * 0.22 - wSkin * 0.18), 0.0, 1.0);
        effD = clamp(effD * (1.0 - wHair * 0.28 + wBg * 0.12), 0.0, 1.0);
      } else if (uMode < 1.5) {
        effH = clamp(effH * (1.0 + wHair * 0.22 - wBg * 0.12 - wSkin * 0.08), 0.0, 1.0);
      } else {
        effH = clamp(effH * (0.78 - wBg * 0.25 - wSkin * 0.20), 0.0, 1.0);
      }
    }

    if (wAcc > 0.22) {
      float damp = 1.0 - clamp((wAcc - 0.22) / 0.52, 0.0, 1.0) * uGlassesProt * 0.65;
      effH *= damp;
      effD *= max(0.35, damp);
    }

    // edgeAdp_strict structure-protected YCrCb denoise (g_low=24/255, g_span=48/255, alpha_min=0.48)
    vec2 tx = 1.0 / vec2(textureSize(uNr, 0));
    float yL = toYCbCr(texture(uNr, vUv - vec2(tx.x, 0.0)).rgb).x;
    float yR = toYCbCr(texture(uNr, vUv + vec2(tx.x, 0.0)).rgb).x;
    float yU = toYCbCr(texture(uNr, vUv - vec2(0.0, tx.y)).rgb).x;
    float yD = toYCbCr(texture(uNr, vUv + vec2(0.0, tx.y)).rgb).x;
    float gMag = length(vec2(yR - yL, yD - yU)) * 2.0;
    float edgeW = clamp((gMag - 0.0941) / 0.1882, 0.0, 1.0);
    float effDenY = uHasNr > 0.5 ? effD * (1.0 - edgeW * 0.52) : effD;

    float hdDeltaY = clamp(hYcc.x - nYcc.x, -0.133, 0.133);
    float outY = oYcc.x + effDenY * (nYcc.x - oYcc.x) + effH * hdDeltaY;
    // P0-4 chroma-fringe fix: gate chroma replacement on sharp edges (prevents rainbow fringing on
    // upsampled high-contrast text like "LIMITED EDITION") while keeping flat ISO noise fully denoised!
    float chromaEdgeDamp = uIsLowRes > 0.5 ? (1.0 - edgeW * 0.88) : (1.0 - edgeW * 0.50);
    float effC = (uHasNr > 0.5 && uBgD > 0.15 ? clamp(max(effD * uChromaBoost, 0.92), 0.0, 1.0) : clamp(effD * uChromaBoost, 0.0, 1.0)) * chromaEdgeDamp;
    float dCb = nYcc.y - oYcc.y;
    float dCr = nYcc.z - oYcc.z;
    if (edgeW > 0.25) {
      float maxChrD = mix(0.18, 0.035, edgeW);
      dCb = clamp(dCb, -maxChrD, maxChrD);
      dCr = clamp(dCr, -maxChrD, maxChrD);
    }
    float outCb = oYcc.y + effC * dCb;
    float outCr = oYcc.z + effC * dCr;
    fragColor = vec4(toRGB(vec3(outY, outCb, outCr)), o4.a);
  }`;

  const DETAIL_FRAG_SRC = `#version 300 es
  precision highp float;
  in vec2 vUv;
  out vec4 fragColor;

  uniform sampler2D uImg;
  uniform sampler2D uMaskMain; // R=skin, G=hair, B=bg, A=glasses/acc
  uniform sampler2D uMaskAux;  // R=clothes, G=eye, B=brow, A=lip
  uniform vec2 uTexel;
  uniform float uR1;
  uniform float uR2;
  uniform float uEyeAmt;
  uniform float uBrowAmt;
  uniform float uLipAmt;
  uniform float uHairAmt;
  uniform float uSkinProt;
  uniform float uBgCalm;
  uniform float uGlassesProt;

  float luma(vec3 c) { return 0.299 * c.r + 0.587 * c.g + 0.114 * c.b; }

  float iso8(vec2 uv, float r) {
    vec2 dx = vec2(uTexel.x * r, 0.0);
    vec2 dy = vec2(0.0, uTexel.y * r);
    float ax = (luma(texture(uImg, uv - dx).rgb) + luma(texture(uImg, uv + dx).rgb) +
                luma(texture(uImg, uv - dy).rgb) + luma(texture(uImg, uv + dy).rgb)) * 2.0;
    float dg =  luma(texture(uImg, uv - dx - dy).rgb) + luma(texture(uImg, uv + dx - dy).rgb) +
                luma(texture(uImg, uv - dx + dy).rgb) + luma(texture(uImg, uv + dx + dy).rgb);
    return (ax + dg) / 12.0;
  }

  float scharr(vec2 uv, float r) {
    vec2 dx = vec2(uTexel.x * r, 0.0);
    vec2 dy = vec2(0.0, uTexel.y * r);
    float tl = luma(texture(uImg, uv - dx - dy).rgb);
    float tc = luma(texture(uImg, uv - dy).rgb);
    float tr = luma(texture(uImg, uv + dx - dy).rgb);
    float ml = luma(texture(uImg, uv - dx).rgb);
    float mr = luma(texture(uImg, uv + dx).rgb);
    float bl = luma(texture(uImg, uv - dx + dy).rgb);
    float bc = luma(texture(uImg, uv + dy).rgb);
    float br = luma(texture(uImg, uv + dx + dy).rgb);
    float gx = 3.0 * (tr - tl) + 10.0 * (mr - ml) + 3.0 * (br - bl);
    float gy = 3.0 * (bl - tl) + 10.0 * (bc - tc) + 3.0 * (br - tr);
    return length(vec2(gx, gy)) / 16.0;
  }

  void main() {
    vec4 c4 = texture(uImg, vUv);
    vec3 c = c4.rgb;
    float y0 = luma(c);
    float hp1 = y0 - iso8(vUv, uR1);
    float hp2 = y0 - iso8(vUv, uR2);
    float s1 = scharr(vUv, uR1);
    float s2 = scharr(vUv, uR2);

    vec4 mMain = texture(uMaskMain, vUv);
    vec4 mAux  = texture(uMaskAux, vUv);
    float wSkin = mMain.r, wHair = mMain.g, wBg = mMain.b, wAcc = mMain.a;
    float wCloth = mAux.r, wEye = mAux.g, wBrow = mAux.b, wLip = mAux.a;
    float accDamp = wAcc > 0.2 ? (1.0 - clamp((wAcc - 0.2) / 0.55, 0.0, 1.0) * uGlassesProt * 0.72) : 1.0;

    float mx = max(c.r, max(c.g, c.b));
    float hlGuard = mx > 0.89 ? clamp((0.99 - mx) / 0.10, 0.08, 1.0) : 1.0;
    float dY = 0.0;

    if (wEye > 0.15 && uEyeAmt > 0.01) {
      float abs1 = abs(hp1), abs2 = abs(hp2);
      if (abs1 > 0.010 && s1 > 0.025) {
        float g1 = (abs1 - 0.010) / (abs1 - 0.010 + 0.015);
        dY += hp1 * (0.26 + uEyeAmt * 0.56) * g1 * (hp1 > 0.0 ? 0.48 : 0.96) * wEye;
      }
      if (abs2 > 0.014 && s2 > 0.037) {
        float g2 = (abs2 - 0.014) / (abs2 - 0.014 + 0.020);
        dY += hp2 * (0.14 + uEyeAmt * 0.34) * g2 * (hp2 > 0.0 ? 0.42 : 0.90) * wEye;
      }
      dY = clamp(dY * accDamp, -0.070, 0.055);
    } else if (wBrow > 0.15 && uBrowAmt > 0.01) {
      float abs1 = abs(hp1);
      if (abs1 > 0.009 && s1 > 0.023) {
        float gb = (abs1 - 0.009) / (abs1 - 0.009 + 0.016);
        dY += clamp(hp1 * (0.20 + uBrowAmt * 0.48) * gb * (hp1 > 0.0 ? 0.50 : 0.94) * wBrow * accDamp, -0.055, 0.040);
      }
    } else if (wLip > 0.15 && uLipAmt > 0.01) {
      float abs1 = abs(hp1);
      if (abs1 > 0.010 && s1 > 0.025) {
        dY += clamp(hp1 * uLipAmt * 0.56 * ((abs1 - 0.010) / (abs1 - 0.010 + 0.016)) * (hp1 > 0.0 ? 0.52 : 0.88) * wLip, -0.055, 0.043);
      }
    } else {
      if (wHair > 0.22 && uHairAmt > 0.01 && y0 > 0.03 && y0 < 0.93) {
        float fg1 = clamp((s1 - 0.031) / 0.055, 0.0, 1.0);
        float fg2 = clamp((s2 - 0.043) / 0.070, 0.0, 1.0);
        float dH = 0.0;
        if (abs(hp1) > 0.010) dH += hp1 * (0.22 + uHairAmt * 0.52) * fg1 * ((abs(hp1) - 0.010) / (abs(hp1) - 0.010 + 0.016)) * (hp1 > 0.0 ? 0.52 : 0.92);
        if (abs(hp2) > 0.014) dH += hp2 * (0.12 + uHairAmt * 0.30) * fg2 * ((abs(hp2) - 0.014) / (abs(hp2) - 0.014 + 0.020)) * (hp2 > 0.0 ? 0.48 : 0.88);
        dY += clamp(dH * min(1.0, wHair * 1.25) * accDamp, -0.070, 0.055);
      }
      if (wSkin > 0.32 && wHair < 0.35 && uSkinProt > 0.01 && s1 < 0.037 && abs(hp1) < 0.022) {
        float flatW = clamp((0.037 - s1) / 0.025, 0.0, 1.0);
        dY -= hp1 * 0.22 * uSkinProt * flatW * wSkin;
      }
      if (wCloth > 0.45 && s1 > 0.04 && abs(hp1) > 0.012) {
        dY += clamp(hp1 * 0.16 * ((abs(hp1) - 0.012) / (abs(hp1) - 0.012 + 0.022)) * (hp1 > 0.0 ? 0.50 : 0.85) * accDamp, -0.031, 0.024);
      }
      if (wBg > 0.55 && uBgCalm > 0.01 && s1 < 0.029 && abs(hp1) < 0.020) {
        float flatW = clamp((0.029 - s1) / 0.022, 0.0, 1.0);
        dY -= hp1 * 0.20 * uBgCalm * flatW * wBg;
      }
    }

    dY *= hlGuard;
    vec3 outRgb = clamp(c + vec3(dY), 0.0, 1.0);
    fragColor = vec4(outRgb, c4.a);
  }`;

  let _inst = null;
  let _lostCooldownUntil = 0;

  function compileShader(gl, type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(sh) || 'shader compile failed';
      gl.deleteShader(sh);
      throw new Error(log);
    }
    return sh;
  }

  function linkProgram(gl, vsSrc, fsSrc) {
    const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(prog) || 'program link failed';
      gl.deleteProgram(prog);
      throw new Error(log);
    }
    return prog;
  }

  function createContext() {
    if (_inst && !_inst.lost) return _inst;
    if (Date.now() < _lostCooldownUntil) return null;
    if (typeof document === 'undefined') return null;
    try {
      const canvas = document.createElement('canvas');
      const gl = canvas.getContext('webgl2', { premultipliedAlpha: false, preserveDrawingBuffer: true, antialias: false });
      if (!gl) return null;

      const fuseProg = linkProgram(gl, VERT_SRC, FUSE_FRAG_SRC);
      const detProg = linkProgram(gl, VERT_SRC, DETAIL_FRAG_SRC);

      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      const vbo = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

      const state = { canvas, gl, fuseProg, detProg, vao, vbo, lost: false };
      canvas.addEventListener('webglcontextlost', e => {
        e.preventDefault();
        state.lost = true;
        _lostCooldownUntil = Date.now() + 30000;
        AW.AdaptivePerf?.recordRuntimeEvent?.({ type: 'webgl_context_lost', detail: 'WebGL2 compositor context lost' });
      });
      canvas.addEventListener('webglcontextrestored', () => {
        state.lost = false;
        _lostCooldownUntil = 0;
        _inst = null;
      });
      _inst = state;
      return state;
    } catch (e) {
      return null;
    }
  }

  function uploadTex(gl, src, unit, flipY) {
    const tex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, flipY ? 1 : 0);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    if (src && src.data && src.width && src.height) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, src.width, src.height, 0, gl.RGBA, gl.UNSIGNED_BYTE, src.data);
    } else if (src) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, src);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 0]));
    }
    return tex;
  }

  function isAvailable() {
    const ctx = createContext();
    return !!(ctx && !ctx.lost);
  }

  /**
   * GPU-accelerated YCrCb Fusion -> draws result onto target 2D canvas context.
   * Returns true if rendered on GPU, false if caller should fall back to CPU.
   */
  function runFuse(targetCtx, origCanvas, nrCanvas, hdCanvas, w, h, maskPack, opts) {
    const st = createContext();
    if (!st || st.lost) return false;
    const { gl, canvas, fuseProg, vao } = st;
    if (w > gl.getParameter(gl.MAX_TEXTURE_SIZE) || h > gl.getParameter(gl.MAX_TEXTURE_SIZE)) return false;

    const textures = [];
    try {
      canvas.width = w;
      canvas.height = h;
      gl.viewport(0, 0, w, h);
      gl.useProgram(fuseProg);
      gl.bindVertexArray(vao);

      const tOrig = uploadTex(gl, origCanvas, 0, true); textures.push(tOrig);
      const tNr = uploadTex(gl, nrCanvas || null, 1, true); textures.push(tNr);
      const tHd = uploadTex(gl, hdCanvas || null, 2, true); textures.push(tHd);
      const tM1 = uploadTex(gl, maskPack ? { width: maskPack.width, height: maskPack.height, data: maskPack.mainRGBA } : null, 3, true); textures.push(tM1);
      const tM2 = uploadTex(gl, maskPack ? { width: maskPack.width, height: maskPack.height, data: maskPack.auxRGBA } : null, 4, true); textures.push(tM2);

      gl.uniform1i(gl.getUniformLocation(fuseProg, 'uOrig'), 0);
      gl.uniform1i(gl.getUniformLocation(fuseProg, 'uNr'), 1);
      gl.uniform1i(gl.getUniformLocation(fuseProg, 'uHd'), 2);
      gl.uniform1i(gl.getUniformLocation(fuseProg, 'uMaskMain'), 3);
      gl.uniform1i(gl.getUniformLocation(fuseProg, 'uMaskAux'), 4);

      const o = opts || {};
      const bgD = Math.max(0, Math.min(1, (o.nrStrength ?? 80) / 100));
      const fgD = Math.max(0, Math.min(1, bgD * ((o.fgRatio ?? 50) / 100)));
      const modeNum = o.mode === 'ultra' ? 1.0 : (o.mode === 'natural' ? 2.0 : 0.0);
      gl.uniform1f(gl.getUniformLocation(fuseProg, 'uHasNr'), nrCanvas ? 1.0 : 0.0);
      gl.uniform1f(gl.getUniformLocation(fuseProg, 'uHasHd'), hdCanvas ? 1.0 : 0.0);
      gl.uniform1f(gl.getUniformLocation(fuseProg, 'uHasMask'), maskPack ? 1.0 : 0.0);
      gl.uniform1f(gl.getUniformLocation(fuseProg, 'uBgD'), bgD);
      gl.uniform1f(gl.getUniformLocation(fuseProg, 'uFgD'), fgD);
      gl.uniform1f(gl.getUniformLocation(fuseProg, 'uHdAmt'), Math.max(0, Math.min(1, (o.hdStrength ?? 70) / 100)));
      gl.uniform1f(gl.getUniformLocation(fuseProg, 'uChromaBoost'), o.chromaNrBoost ?? 1.25);
      gl.uniform1f(gl.getUniformLocation(fuseProg, 'uGlassesProt'), (o.glassesProtect ?? 85) / 100);
      gl.uniform1f(gl.getUniformLocation(fuseProg, 'uIsLowRes'), o.isLowResAi ? 1.0 : 0.0);
      gl.uniform1f(gl.getUniformLocation(fuseProg, 'uMode'), modeNum);

      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      targetCtx.drawImage(canvas, 0, 0, w, h);
      return true;
    } catch (e) {
      return false;
    } finally {
      for (const t of textures) try { gl.deleteTexture(t); } catch {}
      if (w * h > 4000000) {
        try { canvas.width = 1; canvas.height = 1; } catch {}
      }
    }
  }

  /**
   * GPU-accelerated Isotropic DoG + Scharr 11-Region Portrait Detail pass.
   * Returns true if rendered on GPU, false if caller should fall back to CPU.
   */
  function runDetail(targetCtx, srcCanvas, w, h, maskPack, opts) {
    const st = createContext();
    if (!st || st.lost || !maskPack) return false;
    const { gl, canvas, detProg, vao } = st;
    if (w > gl.getParameter(gl.MAX_TEXTURE_SIZE) || h > gl.getParameter(gl.MAX_TEXTURE_SIZE)) return false;

    const textures = [];
    try {
      canvas.width = w;
      canvas.height = h;
      gl.viewport(0, 0, w, h);
      gl.useProgram(detProg);
      gl.bindVertexArray(vao);

      const tImg = uploadTex(gl, srcCanvas, 0, true); textures.push(tImg);
      const tM1 = uploadTex(gl, { width: maskPack.width, height: maskPack.height, data: maskPack.mainRGBA }, 1, true); textures.push(tM1);
      const tM2 = uploadTex(gl, { width: maskPack.width, height: maskPack.height, data: maskPack.auxRGBA }, 2, true); textures.push(tM2);

      gl.uniform1i(gl.getUniformLocation(detProg, 'uImg'), 0);
      gl.uniform1i(gl.getUniformLocation(detProg, 'uMaskMain'), 1);
      gl.uniform1i(gl.getUniformLocation(detProg, 'uMaskAux'), 2);
      gl.uniform2f(gl.getUniformLocation(detProg, 'uTexel'), 1 / w, 1 / h);

      const minDim = Math.min(w, h);
      const o = opts || {};
      const atten = Math.max(0.25, Math.min(1.0, o.sharpenAtten ?? 1.0));
      gl.uniform1f(gl.getUniformLocation(detProg, 'uR1'), Math.max(1, Math.min(3, Math.round(minDim / 1500))));
      gl.uniform1f(gl.getUniformLocation(detProg, 'uR2'), Math.max(2, Math.min(6, Math.round(minDim / 620))));
      gl.uniform1f(gl.getUniformLocation(detProg, 'uEyeAmt'), ((o.eye ?? 72) / 100) * atten);
      gl.uniform1f(gl.getUniformLocation(detProg, 'uBrowAmt'), ((o.eyebrow ?? 58) / 100) * atten);
      gl.uniform1f(gl.getUniformLocation(detProg, 'uLipAmt'), ((o.lip ?? 30) / 100) * atten);
      gl.uniform1f(gl.getUniformLocation(detProg, 'uHairAmt'), ((o.hair ?? 72) / 100) * atten);
      gl.uniform1f(gl.getUniformLocation(detProg, 'uSkinProt'), (o.skinProt ?? 60) / 100);
      gl.uniform1f(gl.getUniformLocation(detProg, 'uBgCalm'), (o.bgCalm ?? 55) / 100);
      gl.uniform1f(gl.getUniformLocation(detProg, 'uGlassesProt'), (o.glassesProtect ?? 85) / 100);

      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      targetCtx.drawImage(canvas, 0, 0, w, h);
      return true;
    } catch (e) {
      return false;
    } finally {
      for (const t of textures) try { gl.deleteTexture(t); } catch {}
      if (w * h > 4000000) {
        try { canvas.width = 1; canvas.height = 1; } catch {}
      }
    }
  }

  function isContextLost() {
    return !!(_inst && _inst.lost) || Date.now() < _lostCooldownUntil;
  }

  function simulateContextLoss() {
    _lostCooldownUntil = Date.now() + 30000;
    if (_inst && _inst.gl) {
      try {
        const ext = _inst.gl.getExtension('WEBGL_lose_context');
        if (ext) { ext.loseContext(); return true; }
      } catch {}
    }
    if (_inst) {
      _inst.lost = true;
      AW.AdaptivePerf?.recordRuntimeEvent?.({ type: 'webgl_context_lost', detail: 'Simulated WebGL2 context loss' });
      return true;
    }
    return false;
  }

  function releaseScratch() {
    if (_inst && _inst.canvas) {
      try { _inst.canvas.width = 1; _inst.canvas.height = 1; } catch {}
    }
  }

  AW.GpuCompositor = {
    isAvailable,
    isContextLost,
    simulateContextLoss,
    releaseScratch,
    runFuse,
    runDetail
  };
})(typeof globalThis !== 'undefined' ? globalThis : self);
