"""
Extract pure voice (dry voice) segments from a video using ASR + Demucs.

Pipeline:
1. Extract audio.
2. Transcribe with faster-whisper (word-level timestamps).
3. Split transcript into semantic sentences using punctuation and pauses.
4. Use Demucs to separate the entire audio into vocals / no_vocals.
5. For each sentence, compute the no_vocals energy ratio.
6. Export all sentence segments; flag pure-voice ones.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from imageio_ffmpeg import get_ffmpeg_exe

warnings.filterwarnings("ignore", category=UserWarning)

SENTENCE_END_RE = re.compile(r"[。！？.?!]")


def detect_torch_backend() -> str:
    if not torch.cuda.is_available():
        return "cpu"
    if torch.version.hip:
        return "amd-rocm"
    return "nvidia-cuda"


def resolve_torch_device(device_name: str = "auto") -> torch.device:
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        print("Warning: PyTorch accelerator requested but not available; falling back to CPU.")
        device_name = "cpu"
    return torch.device(device_name)


def resolve_whisper_device(device_name: str, backend: str) -> str:
    if device_name == "auto":
        if backend == "nvidia-cuda":
            return "cuda"
        return "cpu"
    if device_name == "cuda" and backend == "amd-rocm":
        print("Warning: faster-whisper does not support ROCm on AMD; using CPU instead.")
        return "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        print("Warning: faster-whisper CUDA requested but no accelerator is available; using CPU instead.")
        return "cpu"
    return device_name


def describe_backend(backend: str) -> str:
    labels = {
        "cpu": "CPU",
        "nvidia-cuda": "NVIDIA CUDA",
        "amd-rocm": "AMD ROCm (via torch.cuda/HIP)",
    }
    return labels.get(backend, backend)


def maybe_configure_rocm_whisper_env(backend: str) -> None:
    if backend != "amd-rocm":
        return
    # CTranslate2 (used by faster-whisper) bundles its own OpenMP runtime,
    # which conflicts with ROCm's OpenMP runtime on Windows/AMD GPUs.
    # This workaround allows both libraries to coexist.
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    print("ROCm detected: set KMP_DUPLICATE_LIB_OK=TRUE for faster-whisper/OpenMP compatibility.")


def print_runtime_config(backend: str, torch_device: torch.device, whisper_device: str) -> None:
    print(f"PyTorch backend: {describe_backend(backend)}")
    print(f"PyTorch device: {torch_device}")
    print(f"faster-whisper device: {whisper_device}")
    if backend == "amd-rocm":
        print("Note: Demucs can use the AMD GPU through PyTorch ROCm, but faster-whisper runs on CPU.")


def extract_audio(video_path: str, wav_path: str, sr: int = 44100) -> None:
    ffmpeg = get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-y",
        "-i", video_path,
        "-vn",
        "-acodec", "pcm_s16le",
        "-ac", "1",
        "-ar", str(sr),
        wav_path,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def load_audio_tensor(path: str, target_sr: int | None = None, device: torch.device | None = None):
    if device is None:
        device = torch.device("cpu")
    data, sr = sf.read(path, dtype="float32")
    if data.ndim == 1:
        wav = torch.from_numpy(data).unsqueeze(0)
    else:
        wav = torch.from_numpy(data).T
    wav = wav.to(device)
    if target_sr is not None and sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
        sr = target_sr
    return wav, sr


def transcribe(audio_path: str, model_size: str = "medium", language: str = "zh", initial_prompt: str = "", whisper_device: str = "cpu"):
    from faster_whisper import WhisperModel
    # faster-whisper uses CTranslate2, which only supports CUDA/CPU.
    # On AMD ROCm, Whisper must run on CPU while PyTorch/Demucs can use ROCm.
    model = WhisperModel(model_size, device=whisper_device, compute_type="int8")
    kwargs = {
        "language": language,
        "word_timestamps": True,
        "vad_filter": True,
        "condition_on_previous_text": True,
    }
    if initial_prompt:
        kwargs["initial_prompt"] = initial_prompt
    segments, info = model.transcribe(audio_path, **kwargs)
    print(f"ASR language: {info.language}, probability: {info.language_probability:.2f}")
    return list(segments)


def split_sentences(segments, max_pause_s: float = 1.0):
    """Split ASR segments into semantic sentences using punctuation and long pauses."""
    sentences = []
    current_words = []

    def flush():
        if not current_words:
            return
        text = "".join(w.word for w in current_words).strip()
        if text:
            sentences.append({
                "text": text,
                "start": current_words[0].start,
                "end": current_words[-1].end,
                "words": current_words,
            })
        current_words.clear()

    prev_end = None
    for seg in segments:
        if seg.words is None:
            continue
        for word in seg.words:
            # Long pause -> new sentence even without punctuation
            if prev_end is not None and (word.start - prev_end) > max_pause_s:
                flush()
            current_words.append(word)
            if SENTENCE_END_RE.search(word.word):
                flush()
            prev_end = word.end
    flush()
    return sentences


def separate_with_demucs(wav_44k: torch.Tensor, sr: int = 44100, device: torch.device | None = None):
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    if device is None:
        device = torch.device("cpu")
    if sr != 44100:
        wav_44k = torchaudio.functional.resample(wav_44k, sr, 44100)
        sr = 44100
    if wav_44k.shape[0] == 1:
        wav_44k = wav_44k.repeat(2, 1)

    model = get_model("htdemucs")
    model.to(device)
    model.eval()

    with torch.no_grad():
        sources = apply_model(model, wav_44k[None], device=device)[0]

    labels = model.sources
    source_dict = {label: sources[i] for i, label in enumerate(labels)}
    vocals = source_dict["vocals"]
    no_vocals = source_dict["drums"] + source_dict["bass"] + source_dict["other"]
    return vocals, no_vocals, sr


def compute_bgm_ratio(start: int, end: int, vocals: torch.Tensor, no_vocals: torch.Tensor) -> float:
    v = vocals[:, start:end]
    nv = no_vocals[:, start:end]
    v_energy = torch.sum(v ** 2).item()
    nv_energy = torch.sum(nv ** 2).item()
    total = v_energy + nv_energy
    if total == 0:
        return 0.0
    return nv_energy / total


def format_time(seconds: float) -> str:
    m = int(seconds // 60)
    s = seconds % 60
    return f"{m}:{s:05.2f}"


def clear_output_dir(out_dir: Path) -> None:
    if not out_dir.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        return
    for child in out_dir.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def write_whisper_outputs(out_dir: Path, video_name: str, segments, sentences) -> tuple[Path, Path]:
    transcript_path = out_dir / "whisper_transcript.txt"
    with open(transcript_path, "w", encoding="utf-8") as f:
        f.write(f"# Whisper transcript from {video_name}\n")
        f.write("# start_s\tend_s\ttext\n")
        for seg in segments:
            text = (seg.text or "").strip()
            f.write(f"{seg.start:.3f}\t{seg.end:.3f}\t{text}\n")

    sentences_path = out_dir / "whisper_sentences.txt"
    with open(sentences_path, "w", encoding="utf-8") as f:
        f.write(f"# Whisper sentences from {video_name}\n")
        f.write("# start_s\tend_s\tduration_s\ttext\n")
        for sent in sentences:
            start_s = sent["start"]
            end_s = sent["end"]
            dur = end_s - start_s
            text = sent["text"]
            f.write(f"{start_s:.3f}\t{end_s:.3f}\t{dur:.3f}\t{text}\n")

    return transcript_path, sentences_path


class CachedWord:
    def __init__(self, start: float, end: float, word: str):
        self.start = start
        self.end = end
        self.word = word


class CachedSegment:
    def __init__(self, start: float, end: float, text: str):
        self.start = start
        self.end = end
        self.end = end
        self.text = text
        self.words = [CachedWord(start, end, text)] if text else []


def load_whisper_segments(transcript_path: Path):
    if not transcript_path.exists():
        raise FileNotFoundError(f"Whisper transcript file not found: {transcript_path}")

    segments = []
    with open(transcript_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t", 2)
            if len(parts) != 3:
                continue
            start_s, end_s, text = parts
            segments.append(CachedSegment(float(start_s), float(end_s), text))
    return segments


def main():
    parser = argparse.ArgumentParser(description="Extract pure voice segments using ASR + Demucs.")
    parser.add_argument("video", help="Input video path")
    parser.add_argument("--model", default="medium", help="Whisper model size (tiny/base/small/medium/large-v3)")
    parser.add_argument("--language", default="zh", help="ASR language code (default zh)")
    parser.add_argument("--initial-prompt", default="以下是视频博主的视频，请根据一段字幕（即一个画面容纳的文字量）和语义来进行标点符号。", help="Initial prompt to encourage punctuation")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="Device for PyTorch stages (Demucs): auto/cpu/cuda. On AMD ROCm, use cuda here.")
    parser.add_argument("--whisper-device", choices=["auto", "cpu", "cuda"], default="auto", help="Device for faster-whisper: auto/cpu/cuda. On AMD ROCm, auto/cuda will fall back to cpu.")
    parser.add_argument("--max-pause", type=float, default=1.0, help="Max pause within a sentence in seconds (default 1.0)")
    parser.add_argument("--bgm-threshold", type=float, default=0.05, help="no_vocals energy ratio threshold (default 0.15)")
    parser.add_argument("--output-dir", default="voice_segments_asr", help="Output directory")
    parser.add_argument("--skip-whisper", action="store_true", help="Skip faster-whisper and reuse whisper_sentences.txt from the output directory")
    parser.add_argument("--concat", action="store_true", help="Also save concatenated pure-voice WAV")
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"Error: file not found: {video_path}", file=sys.stderr)
        sys.exit(1)

    backend = detect_torch_backend()
    torch_device = resolve_torch_device(args.device)
    whisper_device = resolve_whisper_device(args.whisper_device, backend)
    maybe_configure_rocm_whisper_env(backend)
    print_runtime_config(backend, torch_device, whisper_device)

    out_dir = Path(args.output_dir)
    transcript_path = out_dir / "whisper_transcript.txt"
    should_clear_output = not args.skip_whisper
    if should_clear_output:
        clear_output_dir(out_dir)
        print(f"Cleared output directory: {out_dir.resolve()}")
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"Keeping output directory for --skip-whisper: {out_dir.resolve()}")

    wav_path = out_dir / "_temp_audio.wav"
    print(f"[1/5] Extracting audio from {video_path.name} ...")
    extract_audio(str(video_path), str(wav_path), sr=44100)

    print("[2/5] Loading audio ...")
    wav_44k, sr44 = load_audio_tensor(str(wav_path), target_sr=None, device=torch_device)
    total_dur = wav_44k.shape[-1] / sr44
    print(f"Audio duration: {total_dur:.2f}s")

    if args.skip_whisper:
        print("[3/5] Skipping faster-whisper and loading existing whisper_transcript.txt ...")
        segments = load_whisper_segments(transcript_path)
        sentences = split_sentences(segments, max_pause_s=args.max_pause)
        print(f"Loaded {len(segments)} cached Whisper segments from: {transcript_path}")
        print(f"Split cached segments into {len(sentences)} sentences")
    else:
        print(f"[3/5] Transcribing with faster-whisper ({args.model}) ...")
        segments = transcribe(str(wav_path), model_size=args.model, language=args.language, initial_prompt=args.initial_prompt, whisper_device=whisper_device)
        sentences = split_sentences(segments, max_pause_s=args.max_pause)
        transcript_path, sentences_path = write_whisper_outputs(out_dir, video_path.name, segments, sentences)
        print(f"ASR produced {len(segments)} segments, split into {len(sentences)} sentences")
        print(f"Saved Whisper transcript: {transcript_path}")
        print(f"Saved Whisper sentences: {sentences_path}")

    if not sentences:
        print("Error: no sentences available for post-processing.", file=sys.stderr)
        wav_path.unlink(missing_ok=True)
        sys.exit(1)

    report_path = out_dir / "all_segments.txt"
    for stale_path in (report_path,):
        stale_path.unlink(missing_ok=True)
    for stale_dir in (out_dir / "pure_voice", out_dir / "with_bgm"):
        if stale_dir.exists():
            shutil.rmtree(stale_dir)

    pure_dir = out_dir / "pure_voice"
    bgm_dir = out_dir / "with_bgm"
    pure_dir.mkdir(exist_ok=True)
    bgm_dir.mkdir(exist_ok=True)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# All ASR sentence segments from {video_path.name}\n")
        f.write(f"# BGM threshold: {args.bgm_threshold}\n")
        f.write("# start_s\tend_s\tduration_s\tbgm_ratio\ttype\ttext\tfile\n")

    print("[4/5] Running Demucs source separation ...")
    vocals, no_vocals, sr_sep = separate_with_demucs(wav_44k, sr44, device=torch_device)
    n_sep = min(vocals.shape[-1], no_vocals.shape[-1], wav_44k.shape[-1])
    vocals = vocals[..., :n_sep]
    no_vocals = no_vocals[..., :n_sep]
    wav_44k = wav_44k[..., :n_sep]

    print("[5/5] Detecting BGM per sentence and exporting ...")

    concat_parts = []
    pure_entries = []
    kept_count = 0
    bgm_count = 0

    for idx, sent in enumerate(sentences, 1):
        start_s = sent["start"]
        end_s = sent["end"]
        text = sent["text"]
        dur = end_s - start_s

        start_sample = int(start_s * sr_sep)
        end_sample = int(end_s * sr_sep)
        start_sample = max(0, min(start_sample, n_sep))
        end_sample = max(0, min(end_sample, n_sep))
        if end_sample <= start_sample:
            continue

        ratio = compute_bgm_ratio(start_sample, end_sample, vocals, no_vocals)
        is_pure = ratio < args.bgm_threshold

        segment = wav_44k[:, start_sample:end_sample].cpu().numpy().T
        kind = "voice" if is_pure else "bgm"
        if is_pure:
            kept_count += 1
            seg_path = pure_dir / f"voice_{idx:03d}_{start_sample:09d}_{end_sample:09d}.wav"
            concat_parts.append(segment)
            pure_entries.append({
                "idx": idx,
                "start_s": start_s,
                "end_s": end_s,
                "ratio": ratio,
                "file": seg_path.name,
                "text": text,
            })
        else:
            bgm_count += 1
            seg_path = bgm_dir / f"bgm_{idx:03d}_{start_sample:09d}_{end_sample:09d}.wav"

        sf.write(seg_path, segment, sr_sep)
        status = "KEEP" if is_pure else "BGM"
        print(f"  {idx:03d}: {format_time(start_s)} - {format_time(end_s)}  dur={dur:.2f}s  bgm_ratio={ratio:.3f}  [{status}]  {text[:60]}")

        with open(report_path, "a", encoding="utf-8") as f:
            f.write(f"{start_s:.3f}\t{end_s:.3f}\t{dur:.3f}\t{ratio:.4f}\t{kind}\t{text}\t{seg_path.name}\n")

    if args.concat and concat_parts:
        concat = np.concatenate(concat_parts, axis=0)
        concat_path = pure_dir / "voice_all_concat.wav"
        sf.write(concat_path, concat, sr_sep)
        print(f"Saved concatenated pure-voice file: {concat_path}")

    wav_path.unlink(missing_ok=True)

    if pure_entries:
        print("\nPure voice segments sorted by bgm_ratio (ascending):")
        for entry in sorted(pure_entries, key=lambda item: item["ratio"]):
            print(
                f"  {entry['idx']:03d}: {format_time(entry['start_s'])} - {format_time(entry['end_s'])}  "
                f"bgm_ratio={entry['ratio']:.3f}  {entry['file']}  {entry['text'][:60]}"
            )

    print(f"\nDone. Exported {kept_count + bgm_count} sentences: {kept_count} pure voice, {bgm_count} with BGM.")
    print(f"Output directory: {out_dir.resolve()}")
    print(f"Segment report: {report_path}")


if __name__ == "__main__":
    main()
