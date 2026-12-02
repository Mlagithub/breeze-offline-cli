#!/usr/bin/env python3
"""Breeze 有声剧压测：把一本小说的一批台词跑一遍，回答四个问题。

  1) 速度：RTF（生成耗时 / 音频时长）、端到端时延、整本要跑多久
  2) 完整性：有没有漏读、截断、重复、一句被说断
  3) 一致性：同一角色跨句的音色漂移（MFCC 相似度 + 基频离散度）
  4) 音频质量：削波、静音比例、首尾静音、内部长停顿

用法（在能连到 adapter 的机器上跑，CPU 即可，除了 --asr-model）：

  pip install -r requirements.txt
  python stress_test.py --script sample_lines.jsonl --out results/run1
  python stress_test.py --script novel_ch1.txt --repeat 2 --concurrency 2
  python stress_test.py --script lines.jsonl --asr-model /models/faster-whisper-large-v3

脚本格式：
  *.jsonl  每行 {"speaker": "ada", "text": "...", "instruction": "...", ...}
           可选字段：voiceId（等价 speaker）、emotion、emotionScale、speed、subtext、seed
  *.txt    每行 `角色: 台词`，空行和 # 开头的行忽略

输出：
  <out>/audio/*.wav         逐句音频
  <out>/utterances.jsonl    逐句指标
  <out>/summary.json        汇总 + 每个角色的音色漂移
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests

CJK_KEEP = re.compile(r"[^0-9A-Za-z\u4e00-\u9fff]")
EVENT_MARK = re.compile(r"\[[^\]]*\]|\([^)]*\)|（[^）]*）")


# --------------------------------------------------------------------------- #
# 输入
# --------------------------------------------------------------------------- #
def parse_script(path: Path) -> list[dict]:
    text = path.read_text("utf-8")
    items: list[dict] = []
    if path.suffix.lower() == ".jsonl":
        for ln, line in enumerate(text.splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                sys.exit(f"{path}:{ln} 不是合法 JSONL：{e}")
            speaker = obj.get("speaker") or obj.get("voiceId")
            if not speaker or not obj.get("text"):
                sys.exit(f"{path}:{ln} 缺 speaker/voiceId 或 text")
            items.append({**obj, "speaker": speaker})
    else:
        for ln, line in enumerate(text.splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            m = re.match(r"^([^:：]{1,40})[:：]\s*(.+)$", line)
            if not m:
                sys.exit(f"{path}:{ln} 不是 `角色: 台词` 格式：{line[:40]}")
            items.append({"speaker": m.group(1).strip(), "text": m.group(2).strip()})
    if not items:
        sys.exit("脚本里没有任何台词")
    return items


def plain_text(s: str) -> str:
    """去掉停顿符、标签、标点，只留会被念出来的字。"""
    s = re.sub(r"…+|—+|\.\.\.", "", s)
    s = EVENT_MARK.sub("", s)
    return CJK_KEEP.sub("", s)


# --------------------------------------------------------------------------- #
# 音频读取与基础指标
# --------------------------------------------------------------------------- #
def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw == 2:
        y = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        y = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648.0
    elif sw == 1:
        y = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"不支持的采样位宽 {sw}")
    if ch > 1:
        y = y.reshape(-1, ch).mean(1)
    return y, sr


def frame_db(y: np.ndarray, sr: int, frame_ms: int = 20) -> np.ndarray:
    n = max(1, int(sr * frame_ms / 1000))
    m = len(y) // n
    if m == 0:
        return np.array([-120.0])
    fr = y[: m * n].reshape(m, n)
    return 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-9)


def audio_health(y: np.ndarray, sr: int) -> dict:
    db = frame_db(y, sr)
    voiced = np.where(db > -40.0)[0]
    if len(voiced) == 0:
        return {"peak_dbfs": -120.0, "clip_ratio": 0.0, "silence_ratio": 1.0,
                "lead_sil_s": round(len(y) / sr, 2), "trail_sil_s": 0.0, "internal_long_sil": 0}
    first, last = voiced[0], voiced[-1] + 1
    frame = sr * 20 // 1000
    runs, i, long_runs = [], first, 0
    while i < last:
        if db[i] <= -40.0:
            j = i
            while j < last and db[j] <= -40.0:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    for a, b in runs:
        if (b - a) * frame >= 0.5 * sr:
            long_runs += 1
    return {
        "peak_dbfs": round(float(20 * np.log10(np.abs(y).max() + 1e-9)), 2),
        "clip_ratio": round(float((np.abs(y) >= 0.999).mean()), 6),
        "silence_ratio": round(float((db <= -40.0).mean()), 4),
        "lead_sil_s": round(float(first * frame / sr), 2),
        "trail_sil_s": round(float((len(db) - last) * frame / sr), 2),
        "internal_long_sil": long_runs,
    }


# --------------------------------------------------------------------------- #
# MFCC / 基频（纯 numpy，避免额外依赖）
# --------------------------------------------------------------------------- #
_FB_CACHE: dict = {}


def _hz2mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel2hz(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def _mel_fb(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    key = (sr, n_fft, n_mels, fmin, fmax)
    if key in _FB_CACHE:
        return _FB_CACHE[key]
    fmax = min(fmax, sr / 2)
    bins = np.floor((n_fft + 1) * _mel2hz(np.linspace(_hz2mel(fmin), _hz2mel(fmax), n_mels + 2)) / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        l, c, r = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
        c = max(c, l + 1)
        r = max(r, c + 1)
        for k in range(l, c):
            fb[m - 1, k] = (k - l) / (c - l)
        for k in range(c, r):
            fb[m - 1, k] = (r - k) / (r - c)
    _FB_CACHE[key] = fb
    return fb


def _dct_matrix(n: int, k: int) -> np.ndarray:
    m = np.empty((k, n))
    for i in range(k):
        m[i] = np.cos(np.pi * i * (2 * np.arange(n) + 1) / (2 * n))
    m[0] *= 1 / np.sqrt(2)
    return m * np.sqrt(2.0 / n)


def mfcc(y: np.ndarray, sr: int, n_mels: int = 40, n_ceps: int = 20) -> np.ndarray:
    n_fft, hop = 1024, 480
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))
    fr = np.lib.stride_tricks.sliding_window_view(y, n_fft)[::hop]
    spec = np.abs(np.fft.rfft(fr * np.hanning(n_fft), axis=1)) ** 2
    logmel = np.log(spec @ _mel_fb(sr, n_fft, n_mels, 60, 8000).T + 1e-8)
    return logmel @ _dct_matrix(n_mels, n_ceps).T


def speaker_signature(y: np.ndarray, sr: int) -> np.ndarray:
    c = mfcc(y, sr)[:, 1:]
    v = np.concatenate([c.mean(0), c.std(0)])
    n = np.linalg.norm(v) + 1e-9
    return v / n


def f0_median(y: np.ndarray, sr: int) -> float | None:
    frame, hop = 960, 480  # 40 ms / 20 ms
    if len(y) < frame:
        return None
    fr = np.lib.stride_tricks.sliding_window_view(y, frame)[::hop]
    rms = np.sqrt((fr ** 2).mean(1))
    if rms.max() <= 1e-4:
        return None
    voiced = fr[rms > max(rms.max() * 0.15, 1e-4)]
    if len(voiced) == 0:
        return None
    spec = np.fft.rfft(voiced, 2 * frame, axis=1)
    ac = np.fft.irfft(np.abs(spec) ** 2, axis=1)[:, :frame]
    ac = ac / (ac[:, :1] + 1e-9)
    lo, hi = int(sr / 400), int(sr / 60)
    seg = ac[:, lo:hi]
    lag = seg.argmax(1) + lo
    peak = seg.max(1)
    ok = peak > 0.3
    if not ok.any():
        return None
    return float(np.median(sr / lag[ok]))


# --------------------------------------------------------------------------- #
# 字错率
# --------------------------------------------------------------------------- #
def edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def make_asr(model_dir: str):
    from faster_whisper import WhisperModel  # 可选依赖
    return WhisperModel(model_dir, device="cuda", compute_type="float16")


def transcribe(model, path: Path) -> str:
    segments, _ = model.transcribe(str(path), language="zh", beam_size=1, vad_filter=False)
    return "".join(s.text for s in segments)


# --------------------------------------------------------------------------- #
# 请求
# --------------------------------------------------------------------------- #
_tls = threading.local()


def session() -> requests.Session:
    if not hasattr(_tls, "s"):
        _tls.s = requests.Session()
    return _tls.s


def call_tts(base: str, item: dict, seed: int | None, timeout: float) -> tuple[bytes, dict, float]:
    body = {"text": item["text"], "voiceId": item["speaker"]}
    if item.get("instruction") is not None:
        body["instruction"] = item["instruction"]
    for k in ("emotion", "emotionScale", "speed", "subtext", "max_new_tokens"):
        if item.get(k) is not None:
            body[k] = item[k]
    s = item.get("seed", seed)
    if s is not None:
        body["seed"] = int(s)
    t0 = time.perf_counter()
    r = session().post(f"{base.rstrip('/')}/tts", json=body, timeout=timeout)
    elapsed = time.perf_counter() - t0
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    return r.content, r.headers, elapsed


# --------------------------------------------------------------------------- #
# 汇总
# --------------------------------------------------------------------------- #
def pct(vals: list[float], p: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(p / 100 * (len(s) - 1)))))
    return s[idx]


def summarize(rows: list[dict], cfg: dict) -> dict:
    ok = [r for r in rows if r.get("error") is None]
    rtf = [r["rtf"] for r in ok if r.get("rtf")]
    lat = [r["wall_s"] for r in ok]
    cps = [r["chars_per_sec"] for r in ok if r.get("chars_per_sec")]

    speakers: dict[str, dict] = {}
    for spk, group in _group_by(ok, "speaker").items():
        sigs = np.stack([r["_sig"] for r in group])
        centroid = sigs.mean(0)
        centroid /= np.linalg.norm(centroid) + 1e-9
        cos = sigs @ centroid
        f0s = [r["f0"] for r in group if r.get("f0")]
        semis = [12 * np.log2(f / 50.0) for f in f0s]
        speakers[spk] = {
            "utterances": len(group),
            "audio_s": round(sum(r["audio_s"] for r in group), 1),
            "similarity_mean": round(float(cos.mean()), 4),
            "similarity_min": round(float(cos.min()), 4),
            "f0_median_hz": round(float(np.median(f0s)), 1) if f0s else None,
            "f0_std_semitones": round(float(np.std(semis)), 2) if len(semis) > 1 else None,
        }

    determinism = {}
    for key, group in _group_by([r for r in ok if r.get("take") is not None], "_key").items():
        if len(group) < 2:
            continue
        cos = [float(np.dot(a["_sig"], b["_sig"])) for a, b in zip(group, group[1:])]
        det = [abs(a["audio_s"] - b["audio_s"]) for a, b in zip(group, group[1:])]
        determinism[key] = {"n": len(group), "min_similarity": round(min(cos), 4),
                            "max_duration_delta_s": round(max(det), 3)}

    health = {
        "max_clip_ratio": round(max((r["clip_ratio"] for r in ok), default=0), 6),
        "mean_silence_ratio": round(float(np.mean([r["silence_ratio"] for r in ok])), 4) if ok else None,
        "max_lead_sil_s": round(max((r["lead_sil_s"] for r in ok), default=0), 2),
        "max_trail_sil_s": round(max((r["trail_sil_s"] for r in ok), default=0), 2),
        "mean_internal_long_sil": round(float(np.mean([r["internal_long_sil"] for r in ok])), 2) if ok else None,
    }

    cer = [r["cer"] for r in ok if r.get("cer") is not None]
    total_audio = sum(r["audio_s"] for r in ok)
    total_gen = sum(r.get("gen_s") or 0 for r in ok)

    return {
        "config": cfg,
        "totals": {
            "utterances": len(rows),
            "failed": len(rows) - len(ok),
            "audio_seconds": round(total_audio, 1),
            "audio_minutes": round(total_audio / 60, 2),
            "gen_seconds": round(total_gen, 1),
            "wall_seconds": round(sum(lat), 1),
            "overall_rtf": round(total_gen / total_audio, 3) if total_audio else None,
            "audio_minutes_per_wall_hour": round(total_audio / 60 / (sum(lat) / 3600), 2) if lat else None,
        },
        "latency_s": {"p50": round(pct(lat, 50), 2), "p95": round(pct(lat, 95), 2), "max": round(max(lat), 2)} if lat else {},
        "rtf": {"p50": round(pct(rtf, 50), 3), "p95": round(pct(rtf, 95), 3), "max": round(max(rtf), 3)} if rtf else {},
        "chars_per_sec": {"p50": round(pct(cps, 50), 2), "min": round(min(cps), 2), "max": round(max(cps), 2)} if cps else {},
        "audio_health": health,
        "speakers": speakers,
        "determinism": determinism,
        "asr": {"enabled": bool(cer), "cer_p50": round(pct(cer, 50), 4) if cer else None,
                "cer_mean": round(float(np.mean(cer)), 4) if cer else None} if cer else {"enabled": False},
        "flags": _flags(ok),
    }


def _group_by(rows: list[dict], key: str) -> dict:
    out: dict = {}
    for r in rows:
        out.setdefault(r[key], []).append(r)
    return out


def _flags(ok: list[dict]) -> dict:
    counts = {"too_slow_or_truncated": 0, "too_fast_or_skipped": 0,
              "silence_heavy": 0, "internal_long_pause": 0,
              "clipping": 0, "rtf_high": 0}
    for r in ok:
        cps = r.get("chars_per_sec")
        if cps and cps < 2.5:
            counts["too_slow_or_truncated"] += 1
        if cps and cps > 7.5:
            counts["too_fast_or_skipped"] += 1
        if r["silence_ratio"] > 0.45:
            counts["silence_heavy"] += 1
        if r["internal_long_sil"] > 0:
            counts["internal_long_pause"] += 1
        if r["clip_ratio"] > 0.001:
            counts["clipping"] += 1
        if r.get("rtf") and r["rtf"] > 2.0:
            counts["rtf_high"] += 1
    return counts


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Breeze 有声剧压测")
    ap.add_argument("--adapter", default="http://127.0.0.1:4180", help="breeze-adapter 地址")
    ap.add_argument("--script", required=True, help="台词脚本 .jsonl 或 `角色: 台词` .txt")
    ap.add_argument("--out", default="results/run1", help="输出目录")
    ap.add_argument("--repeat", type=int, default=1, help="每条台词重复次数（固定 seed，用于验证确定性）")
    ap.add_argument("--concurrency", type=int, default=1, help="并发请求数（adapter 通常串行，用于测排队）")
    ap.add_argument("--timeout", type=float, default=180.0, help="单请求超时秒数")
    ap.add_argument("--seed", type=int, default=42, help="固定种子；--no-seed 则用服务端默认")
    ap.add_argument("--no-seed", action="store_true")
    ap.add_argument("--asr-model", default=None, help="faster-whisper 模型目录；给了才算 CER")
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 条")
    ap.add_argument("--allow-missing-voices", action="store_true")
    ap.add_argument("--force", action="store_true", help="上游 /health 不正常也继续")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    base = args.adapter.rstrip("/")

    # 预检
    try:
        h = requests.get(f"{base}/health", timeout=10).json()
    except Exception as e:
        sys.exit(f"连不上 adapter {base}：{e}")
    print(f"adapter: ok={h.get('ok')} runtime={h.get('runtime')} voices={len(h.get('voices') or [])}")
    if not h.get("ok") and not args.force:
        sys.exit(f"上游 breeze 不正常：{h.get('upstream')}（--force 可强行继续）")

    voices = requests.get(f"{base}/voices", timeout=10).json()
    items = parse_script(Path(args.script))
    if args.limit:
        items = items[: args.limit]
    missing = sorted({i["speaker"] for i in items if i["speaker"] not in voices})
    if missing and not args.allow_missing_voices:
        sys.exit(f"这些角色还没注册音色：{missing}\n先在声场「角色音色」里克隆，或 POST {base}/voices")

    seed = None if args.no_seed else args.seed
    tasks = []
    for take in range(max(1, args.repeat)):
        for idx, it in enumerate(items):
            tasks.append((take, idx, it))
    print(f"台词 {len(items)} 条 × {max(1, args.repeat)} = {len(tasks)} 次请求，"
          f"并发 {args.concurrency}，输出 {out}")

    asr = make_asr(args.asr_model) if args.asr_model else None
    rows: list[dict] = []
    done = 0
    lock = threading.Lock()

    def work(task):
        take, idx, it = task
        name = f"{idx:05d}_{take}_{re.sub(r'[^0-9A-Za-z_-]', '', it['speaker'])[:16]}"
        row = {"index": idx, "take": take if args.repeat > 1 else None, "speaker": it["speaker"],
               "text": it["text"], "instruction": it.get("instruction"), "error": None,
               "_key": f"{it['speaker']}|{it['text']}|{it.get('instruction') or ''}"}
        try:
            wav, headers, wall = call_tts(base, it, seed, args.timeout)
            path = out / "audio" / f"{name}.wav"
            path.write_bytes(wav)
            y, sr = read_wav(path)
            dur = len(y) / sr
            gen = float(headers.get("X-Gen-Seconds") or wall)
            nchars = len(plain_text(it["text"]))
            row.update({
                "audio": str(path), "wall_s": round(wall, 3), "gen_s": round(gen, 3),
                "audio_s": round(dur, 3), "rtf": round(gen / dur, 3) if dur else None,
                "chars": nchars, "chars_per_sec": round(nchars / dur, 2) if dur else None,
                "backstop": headers.get("X-Backstop"),
                **audio_health(y, sr), "_sig": speaker_signature(y, sr), "f0": f0_median(y, sr),
            })
            if asr is not None:
                hyp = transcribe(asr, path)
                ref = plain_text(it["text"])
                row["cer"] = round(edit_distance(ref, plain_text(hyp)) / max(1, len(ref)), 4)
                row["asr"] = hyp[:200]
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {e}"
        return row

    t_start = time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        futures = [pool.submit(work, t) for t in tasks]
        for fut in as_completed(futures):
            row = fut.result()
            with lock:
                rows.append(row)
                done += 1
                tag = "ERR" if row.get("error") else (f"{row['rtf']:.2f}" if row.get("rtf") is not None else "-")
                print(f"[{done}/{len(tasks)}] {row['speaker']:<12} rtf={tag} "
                      f"audio={row.get('audio_s', 0):.1f}s {row.get('error') or ''}", flush=True)
    wall = time.time() - t_start

    rows.sort(key=lambda r: (r["index"], r["take"] or 0))
    with open(out / "utterances.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if not k.startswith("_")}, ensure_ascii=False) + "\n")
    summary = summarize(rows, {"adapter": base, "script": args.script, "repeat": args.repeat,
                               "concurrency": args.concurrency, "seed": seed, "wall_s": round(wall, 1)})
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), "utf-8")

    t = summary["totals"]
    print("\n===== 汇总 =====")
    print(f"句子 {t['utterances']}  失败 {t['failed']}  音频 {t['audio_minutes']} 分钟  "
          f"总耗时 {t['wall_seconds']}s")
    print(f"整体 RTF {t['overall_rtf']}  每小时可产 {t['audio_minutes_per_wall_hour']} 分钟音频")
    if summary["rtf"]:
        print(f"RTF p50/p95/max = {summary['rtf']['p50']}/{summary['rtf']['p95']}/{summary['rtf']['max']}")
    if summary["chars_per_sec"]:
        print(f"语速 字/秒 p50={summary['chars_per_sec']['p50']} "
              f"({summary['chars_per_sec']['min']}~{summary['chars_per_sec']['max']})")
    print(f"音频健康 {summary['audio_health']}")
    print(f"异常计数 {summary['flags']}")
    if summary.get("asr", {}).get("enabled"):
        print(f"ASR 字错率 p50/mean = {summary['asr']['cer_p50']}/{summary['asr']['cer_mean']}")
    print("\n角色一致性：")
    for spk, s in summary["speakers"].items():
        print(f"  {spk:<14} n={s['utterances']:<3} 相似度均值={s['similarity_mean']} "
              f"最低={s['similarity_min']} f0={s['f0_median_hz']}Hz "
              f"离散={s['f0_std_semitones']}半音")
    print(f"\n明细：{out / 'summary.json'}")


if __name__ == "__main__":
    main()
