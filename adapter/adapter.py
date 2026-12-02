"""breeze-adapter — 把官方 breeze-tts (PyTorch/CUDA) 包装成「声场」要的本地 Breeze 契约。

为什么需要它：
  声场(shengchang-ai-studio)自带的 breeze/server.py 是 MLX 实现，只能跑 Apple Silicon。
  官方 breeze-tts 提供的是 /v1/audio/speech（multipart 进、裸 PCM 出、单并发），
  而声场调用的是 /tts（JSON 进、WAV 出）。本文件做这一层翻译，并补齐 /voices 音色库、
  /voice_design|clone|direction、/health，以及 MLX 版里那套「停顿兜底」。

接口（与 breeze/server.py 对齐，声场无需改动）：
  GET  /health
  GET  /voices                       -> {voiceId: transcript}
  POST /voices                       {id, transcript, wav_base64 | wav_path}
  POST /voice_design                 {text, instruction, cfg_scale=4, seed=42}
  POST /voice_clone                  {text, ref_audio|voiceId, ref_text, seed=42}
  POST /voice_direction              {text, instruction, ref_audio|voiceId, ref_text, cfg_scale=4, seed=42}
  POST /tts                          {text, voiceId, [instruction] | emotion, subtext, speed, [emotionScale], [pauseBackstop], [rawName], [seed], [max_new_tokens]}

上游（官方 breeze-tts）：
  POST {BREEZE_API}/v1/audio/speech  multipart: text, ref_audio, ref_text, instruction, cfg_scale, seed, max_new_tokens
  返回 24 kHz mono s16le 裸 PCM

环境变量：
  BREEZE_API         上游地址，默认 http://127.0.0.1:7860
  BREEZE_PORT        本服务端口，默认 4180（声场默认值）
  BREEZE_VOICES      音色目录，默认 ./voices（id.wav + id.txt）
  BREEZE_SEED        默认种子，默认 42
  BREEZE_CFG         默认 cfg_scale（有指令时），默认 4
  BREEZE_PAUSE_BACKSTOP  1/0，停顿兜底默认开
  BREEZE_STABLE_CLAUSE  1/0，兜底指令里是否追加「保持当前基础音色稳定」，默认 0
  BREEZE_PCM_SR      上游采样率，默认 24000
  BREEZE_CONCURRENCY 同时打到上游的请求数，默认 1（上游是单并发，>1 时会退避重试）
  BREEZE_TIMEOUT     单请求超时秒数，默认 600
  BREEZE_HOST        监听地址，默认 127.0.0.1

启动（单 worker，勿用 --workers）：
  pip install -r requirements.txt
  HY=1 python -m uvicorn adapter:app --host 127.0.0.1 --port 4180

注意：声场侧单请求超时默认 90s。若单句很长（>60s 音频），请在声场配置文件里调大
engineTimeoutMs，或者把长旁白拆成更短的句子（同时也能避开上游 max_new_tokens=1500 的上限，
1500 帧 / 12.5 Hz ≈ 120s 音频）。
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import time
import wave
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response

ROOT = Path(__file__).resolve().parent
VOICES = Path(os.environ.get("BREEZE_VOICES") or ROOT / "voices")
LOGS = Path(os.environ.get("BREEZE_LOGS") or ROOT / "logs")
VOICES.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)

UPSTREAM = (os.environ.get("BREEZE_API") or "http://127.0.0.1:7860").rstrip("/")
HOST = os.environ.get("BREEZE_HOST", "127.0.0.1")
PORT = int(os.environ.get("BREEZE_PORT", "4180"))
DEFAULT_SEED = int(os.environ.get("BREEZE_SEED", "42"))
DEFAULT_CFG = float(os.environ.get("BREEZE_CFG", "4"))
STABLE_CLAUSE = os.environ.get("BREEZE_STABLE_CLAUSE", "0") == "1"
BACKSTOP_DEFAULT = os.environ.get("BREEZE_PAUSE_BACKSTOP", "1") != "0"
SR = int(os.environ.get("BREEZE_PCM_SR", "24000"))
CONCURRENCY = max(1, int(os.environ.get("BREEZE_CONCURRENCY", "1")))
TIMEOUT = float(os.environ.get("BREEZE_TIMEOUT", "600"))
INSTRUCTION_MAX_CHARS = 300

LOG = open(LOGS / "requests.jsonl", "a", encoding="utf-8", buffering=1)
STATS = {"requests": 0, "errors": 0, "max_peak_gb": 0.0}


class Bad(Exception):
    """请求本身有问题，回 400 text/plain。"""


# --------------------------------------------------------------------------- #
# 上游调用
# --------------------------------------------------------------------------- #
async def _post_speech(client: httpx.AsyncClient, *, text: str, ref_name: str | None,
                       ref_bytes: bytes | None, ref_text: str | None,
                       instruction: str | None, cfg: float, seed: int,
                       max_new_tokens: int | None) -> bytes:
    form = {"text": text, "seed": str(int(seed))}
    if ref_bytes is not None:
        form["ref_text"] = ref_text or ""
        files = {"ref_audio": (ref_name or "ref.wav", ref_bytes, "audio/wav")}
    else:
        # 音色设计：没有参考音。放一个哑字段强制 multipart，上游会忽略未知字段。
        files = {"_unused": ("_unused", b"", "application/octet-stream")}
    if instruction:
        form["instruction"] = instruction
        form["cfg_scale"] = f"{float(cfg):g}"
    if max_new_tokens:
        form["max_new_tokens"] = str(int(max_new_tokens))

    last_err = None
    for attempt in range(6):
        resp = await client.post(f"{UPSTREAM}/v1/audio/speech", data=form, files=files)
        if resp.status_code == 409:  # 上游单并发，稍等再试
            last_err = "上游忙(409)"
            await asyncio.sleep(0.4 * (attempt + 1))
            continue
        if resp.status_code != 200:
            raise Bad(f"breeze 上游返回 {resp.status_code}: {resp.text[:400]}")
        return resp.content
    raise Bad(f"breeze 上游持续繁忙：{last_err}")


# --------------------------------------------------------------------------- #
# PCM / WAV / 停顿兜底（移植自 breeze/server.py，保持同样的输出行为）
# --------------------------------------------------------------------------- #
def pcm_to_float(pcm: bytes) -> np.ndarray:
    if len(pcm) % 2:
        pcm = pcm[: len(pcm) - 1]
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


def float_to_wav(y: np.ndarray, sr: int = SR) -> bytes:
    pcm = np.clip(y * 32767.0, -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


SIL_DB, FRAME = -40.0, 240  # 10 ms @ 24 kHz


def silence_runs(audio: np.ndarray):
    n = len(audio) // FRAME
    if n == 0:
        return [], 0, 0
    fr = audio[: n * FRAME].reshape(n, FRAME)
    db = 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-9)
    voiced = np.where(db > SIL_DB)[0]
    if len(voiced) == 0:
        return [], 0, n
    first, last = voiced[0], voiced[-1] + 1
    runs, i = [], first
    while i < last:
        if db[i] <= SIL_DB:
            j = i
            while j < last and db[j] <= SIL_DB:
                j += 1
            runs.append((i * FRAME, j * FRAME))
            i = j
        else:
            i += 1
    return runs, first * FRAME, last * FRAME


def internal_silence_secs(audio: np.ndarray, min_s: float = 0.3) -> float:
    runs, _, _ = silence_runs(audio)
    return float(sum((b - a) for a, b in runs if (b - a) >= min_s * SR)) / SR


def pause_backstop(audio: np.ndarray, text: str):
    """把过长的内部静音压到 1.2s/0.6s，首尾裁到 0.15s。"""
    n_marks = len(re.findall(r"…+|—+", text or ""))
    runs, start, end = silence_runs(audio)
    if end <= start:
        return audio, {"marks": n_marks, "changed": 0}
    long_runs = sorted([r for r in runs if (r[1] - r[0]) > 1.2 * SR], key=lambda r: r[0] - r[1])
    keep = set(long_runs[:n_marks])
    target = {r: (int(1.2 * SR) if r in keep else int(0.6 * SR)) for r in long_runs}
    lead = min(start, int(0.15 * SR))
    trail = min(len(audio) - end, int(0.15 * SR))
    out, cur = [audio[start - lead:start]], start
    for (a, b) in sorted(target):
        out.append(audio[cur:a])
        t = target[(a, b)]
        out.append(audio[a:a + t // 2])
        out.append(audio[b - (t - t // 2):b])
        cur = b
    out.append(audio[cur:end])
    out.append(audio[end:end + trail])
    return np.concatenate(out), {
        "marks": n_marks,
        "changed": len(target),
        "lead_s": round(float(start) / SR, 2),
        "trail_s": round(float(len(audio) - end) / SR, 2),
    }


# --------------------------------------------------------------------------- #
# 指令兜底（与声场 breezeInstruction / breeze server.py 逐字一致）
# --------------------------------------------------------------------------- #
EMOTION_DEGREE = [(0.8, "特别特别"), (0.6, "特别"), (0.4, "比较"), (0, "略带一点")]


def pacing_phrase(speed) -> str:
    try:
        v = float(speed) or 1
    except (TypeError, ValueError):
        v = 1
    if v <= 0.9:
        return "语速稍慢、从容"
    if v >= 1.1:
        return "语速加快，说得紧凑一些"
    return ""


def voice_instruction(emotion, emotion_scale=None, speed=None, subtext=None) -> str:
    frags = []
    if emotion:
        try:
            s = float(emotion_scale) or 0.4
        except (TypeError, ValueError):
            s = 0.4
        s = min(1, max(0.1, s))
        frags.append(f"用{next(w for m, w in EMOTION_DEGREE if s >= m)}{emotion}的语气说")
    p = pacing_phrase(speed)
    if p:
        frags.append(p)
    st = str(subtext or "").strip()[:100]
    if st:
        frags.append(f"这句话的情绪来由是：{st}")
    if STABLE_CLAUSE and frags:
        frags.append("保持当前基础音色稳定")
    return f"{'，'.join(frags)}。" if frags else ""


# --------------------------------------------------------------------------- #
# 音色
# --------------------------------------------------------------------------- #
def _voice_files(vid: str) -> tuple[Path, Path]:
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", vid or ""):
        raise Bad("invalid voiceId")
    return VOICES / f"{vid}.wav", VOICES / f"{vid}.txt"


def resolve_ref(body: dict) -> tuple[str, bytes, str]:
    """返回 (文件名, wav 字节, 参考文本)。"""
    vid = body.get("voiceId")
    if vid:
        wav, txt = _voice_files(vid)
        if not wav.exists() or not txt.exists():
            raise Bad(f"unknown voiceId: {vid}")
        return wav.name, wav.read_bytes(), txt.read_text("utf-8").strip()
    ref, ref_text = body.get("ref_audio"), body.get("ref_text")
    if not ref or not ref_text:
        raise Bad("ref_audio/voiceId and ref_text are required")
    if os.path.isabs(ref) and os.path.exists(ref):
        return Path(ref).name, Path(ref).read_bytes(), ref_text
    try:
        data = base64.b64decode(ref, validate=True)
    except Exception:
        raise Bad("ref_audio must be an existing absolute path or base64 WAV")
    return "ref.wav", data, ref_text


# --------------------------------------------------------------------------- #
# 合成
# --------------------------------------------------------------------------- #
async def synth(app: FastAPI, kind: str, text: str, *, instruction: str | None = None,
                ref: tuple[str, bytes, str] | None = None, cfg: float | None = None,
                seed=None, meta: dict | None = None, backstop: bool = False,
                max_new_tokens: int | None = None) -> Response:
    if not text or not str(text).strip():
        raise Bad("text is required")
    seed = DEFAULT_SEED if seed is None else int(seed)
    if instruction:
        instruction = str(instruction).strip()[:INSTRUCTION_MAX_CHARS] or None
    cfg = DEFAULT_CFG if cfg is None else float(cfg)

    t0 = time.perf_counter()
    async with app.state.sem:
        pcm = await _post_speech(
            app.state.client,
            text=text,
            ref_name=ref[0] if ref else None,
            ref_bytes=ref[1] if ref else None,
            ref_text=ref[2] if ref else None,
            instruction=instruction,
            cfg=cfg,
            seed=seed,
            max_new_tokens=max_new_tokens,
        )
    gen = time.perf_counter() - t0

    audio = pcm_to_float(pcm)
    if audio.size == 0:
        raise Bad("breeze 没有返回音频")
    raw_dur = len(audio) / SR
    raw_sil = internal_silence_secs(audio)
    bs = None
    if backstop:
        audio, bs = pause_backstop(audio, text)
    dur = len(audio) / SR
    wav = float_to_wav(audio)

    STATS["requests"] += 1
    rec = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "kind": kind,
        "chars": len(text),
        "gen_s": round(gen, 2),
        "audio_s": round(dur, 2),
        "rtf": round(gen / dur, 3) if dur else None,
        "seed": seed,
        "instruct": instruction,
        "raw_audio_s": round(raw_dur, 2),
        "raw_internal_sil_s": round(raw_sil, 2),
        "out_internal_sil_s": round(internal_silence_secs(audio), 2),
        "backstop": bs,
        **(meta or {}),
    }
    LOG.write(json.dumps(rec, ensure_ascii=False) + "\n")

    headers = {
        "X-Gen-Seconds": f"{gen:.2f}",
        "X-Audio-Seconds": f"{dur:.2f}",
        "X-RTF": f"{gen / dur:.3f}" if dur else "0",
        "X-Seed": str(seed),
        "X-Raw-Audio-Seconds": f"{raw_dur:.2f}",
        "X-Backstop": "on" if backstop else "off",
    }
    if instruction:
        headers["X-Instruction-B64"] = base64.b64encode(instruction.encode()).decode()
    return Response(content=wav, media_type="audio/wav", headers=headers)


async def guard(fn):
    try:
        return await fn()
    except Bad as e:
        STATS["errors"] += 1
        return PlainTextResponse(str(e), status_code=400)
    except httpx.HTTPError as e:
        STATS["errors"] += 1
        return PlainTextResponse(f"breeze 上游不可达：{type(e).__name__}: {e}", status_code=502)
    except Exception as e:
        STATS["errors"] += 1
        return PlainTextResponse(f"{type(e).__name__}: {e}", status_code=500)


async def body_of(req: Request) -> dict:
    try:
        b = await req.json()
    except Exception:
        raise Bad("body must be JSON")
    if not isinstance(b, dict):
        raise Bad("body must be a JSON object")
    return b


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.client = httpx.AsyncClient(
        timeout=httpx.Timeout(TIMEOUT, connect=10.0),
        limits=httpx.Limits(max_connections=CONCURRENCY + 2, max_keepalive_connections=CONCURRENCY + 2),
    )
    app.state.sem = asyncio.Semaphore(CONCURRENCY)
    app.state.load_seconds = 0.0
    app.state.model_info = await probe()
    yield
    await app.state.client.aclose()


async def probe() -> dict:
    try:
        async with httpx.AsyncClient(timeout=5.0) as c:
            r = await c.get(f"{UPSTREAM}/v1/model")
            return {"ok": r.status_code == 200, **(r.json() if r.status_code == 200 else {"detail": r.text[:200]})}
    except Exception as e:
        return {"ok": False, "detail": f"{type(e).__name__}: {e}"}


app = FastAPI(title="breeze-adapter", lifespan=lifespan)


@app.get("/health")
async def health():
    info = app.state.model_info or {}
    return JSONResponse({
        "ok": bool(info.get("ok", False)),
        "model": UPSTREAM,
        "upstream": info,
        "runtime": "breeze-http",
        "device": "cuda",
        "pause_backstop_default": BACKSTOP_DEFAULT,
        "load_seconds": round(app.state.load_seconds, 1),
        "voices": sorted(p.stem for p in VOICES.glob("*.wav")),
        **STATS,
    })


@app.get("/voices")
async def voices():
    return {
        p.stem: ((VOICES / f"{p.stem}.txt").read_text("utf-8").strip()
                 if (VOICES / f"{p.stem}.txt").exists() else None)
        for p in VOICES.glob("*.wav")
    }


async def _register(b: dict):
    vid, tr = b.get("id"), b.get("transcript")
    if not vid or not re.fullmatch(r"[A-Za-z0-9_\-]+", vid) or not tr:
        raise Bad("id (alnum/_/-) and transcript required")
    if b.get("wav_base64"):
        data = base64.b64decode(b["wav_base64"])
    elif b.get("wav_path") and os.path.exists(b["wav_path"]):
        data = Path(b["wav_path"]).read_bytes()
    else:
        raise Bad("wav_base64 or existing wav_path required")
    (VOICES / f"{vid}.wav").write_bytes(data)
    (VOICES / f"{vid}.txt").write_text(tr.strip() + "\n", "utf-8")
    return JSONResponse({"ok": True, "id": vid})


@app.post("/voices")
async def register_voice(req: Request):
    async def _do():
        return await _register(await body_of(req))
    return await guard(_do)


@app.post("/voice_design")
async def voice_design(req: Request):
    async def _do():
        b = await body_of(req)
        return await synth(app, "voice_design", b.get("text"),
                           instruction=b.get("instruction") or None,
                           cfg=b.get("cfg_scale"), seed=b.get("seed"),
                           max_new_tokens=b.get("max_new_tokens"))
    return await guard(_do)


@app.post("/voice_clone")
async def voice_clone(req: Request):
    async def _do():
        b = await body_of(req)
        return await synth(app, "voice_clone", b.get("text"), ref=resolve_ref(b),
                           seed=b.get("seed"), max_new_tokens=b.get("max_new_tokens"))
    return await guard(_do)


@app.post("/voice_direction")
async def voice_direction(req: Request):
    async def _do():
        b = await body_of(req)
        return await synth(app, "voice_direction", b.get("text"),
                           instruction=b.get("instruction") or None, ref=resolve_ref(b),
                           cfg=b.get("cfg_scale"), seed=b.get("seed"),
                           max_new_tokens=b.get("max_new_tokens"))
    return await guard(_do)


@app.post("/tts")
async def tts(req: Request):
    async def _do():
        b = await body_of(req)
        vid = b.get("voiceId")
        if not vid:
            raise Bad("voiceId is required")
        # 声场给的 instruction 为准；字段缺省/null 才由本地按情绪/语速/潜台词拼；
        # 空字符串 = 纯克隆（不发指令、不带 cfg）。
        if b.get("instruction") is not None:
            ins = str(b["instruction"]).strip()[:INSTRUCTION_MAX_CHARS]
        else:
            ins = voice_instruction(b.get("emotion"), b.get("emotionScale"),
                                    b.get("speed"), b.get("subtext"))
        backstop = BACKSTOP_DEFAULT if b.get("pauseBackstop") is None else bool(b.get("pauseBackstop"))
        meta = {"voiceId": vid}
        if b.get("rawName"):
            meta["rawName"] = re.sub(r"[^A-Za-z0-9_.-]", "", str(b["rawName"]))
        return await synth(
            app,
            "tts_direction" if ins else "tts_clone",
            b.get("text"),
            instruction=ins or None,
            ref=resolve_ref({"voiceId": vid}),
            cfg=b.get("cfg_scale"),
            seed=b.get("seed"),
            meta=meta,
            backstop=backstop,
            max_new_tokens=b.get("max_new_tokens"),
        )
    return await guard(_do)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
