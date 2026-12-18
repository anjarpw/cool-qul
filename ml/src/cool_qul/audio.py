"""Audio in, spectrogram out.

    load_audio(path)      -> samples at 16 kHz, mono, in [-1, 1]
    spectrogram(samples)  -> [frames, 40]: one frame every 10 ms, 40 mel bands
"""

import torch
import torch.nn.functional as F

SAMPLE_RATE = 16_000
WINDOW = 400          # 25 ms
HOP = 160             # 10 ms
N_FFT = 512           # each window is padded with zeros to 512 for the FFT
N_MELS = 40
MARGIN_FRAMES = 12    # the 120 ms of silence kept before the sound
QUIET_PEAK = 0.10     # below this the take is saved with a "quiet" warning (below 0.01: refused)


def load_audio(path) -> torch.Tensor:
    """Read a 16-bit PCM .wav file (a path or a file-like object).
    Returns 16 kHz mono samples in [-1, 1]."""
    import wave
    with wave.open(path if hasattr(path, "read") else str(path), "rb") as w:
        rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError(f"{path}: expected 16-bit PCM, got {8 * width}-bit")
    x = torch.frombuffer(bytearray(raw), dtype=torch.int16).float() / 32768
    x = x.view(-1, channels).mean(dim=1)                          # stereo -> mono
    if rate != SAMPLE_RATE:                                        # simple linear resample
        n = round(len(x) * SAMPLE_RATE / rate)
        x = F.interpolate(x.view(1, 1, -1), size=n, mode="linear").view(-1)
    return x


def save_audio(path, samples: torch.Tensor) -> None:
    """Write 16 kHz mono 16-bit PCM to a path or a file-like object."""
    import wave
    data = (samples.clamp(-1, 1) * 32767).to(torch.int16).numpy().tobytes()
    with wave.open(path if hasattr(path, "write") else str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(data)


def trim(audio: torch.Tensor, margin_ms: int = 120) -> tuple[torch.Tensor, dict]:
    """Cut the silence around the sound, keeping margin_ms before and after.

    Loudness is measured as RMS per 10 ms. The background level is the quietest 10%
    of those. A frame counts as sound when it is above both 2.5 x background and
    8% of the loudest frame.

    Loud frames closer than 250 ms are joined into one piece. A piece shorter than 80 ms
    is dropped when a longer one exists: that is a click (the key or mouse that started
    or stopped the recording), not a syllable. A slow reading with pauses between
    syllables keeps every syllable, since each one lasts well over 80 ms.

    Returns (trimmed audio, info) where info has peak, speech_ms and problems found.
    """
    n = len(audio) // HOP
    info = {"peak": float(audio.abs().max()) if len(audio) else 0.0, "problems": []}
    if n < 3:
        info["problems"].append("too short")
        info["speech_ms"] = 0
        return audio, info
    rms = audio[: n * HOP].view(n, HOP).pow(2).mean(dim=1).sqrt()
    noise = float(rms.quantile(0.1))
    threshold = max(2.5 * noise, 0.08 * float(rms.max()))
    loud = (rms > threshold).nonzero().flatten()
    if info["peak"] < 0.01 or len(loud) == 0:
        info["problems"].append("too quiet: no sound found")
        info["speech_ms"] = 0
        return audio, info
    if (audio.abs() > 0.99).float().mean() > 0.001:
        info["problems"].append("clipped: move the microphone further away")
    elif info["peak"] < QUIET_PEAK:
        info["problems"].append(f"quiet: loudest point is {info['peak']:.0%} of full scale; "
                                "move closer or raise the microphone level")
    pieces = sound_pieces(loud.tolist())
    longest = max(b - a for a, b in pieces)
    kept = [(a, b) for a, b in pieces if b - a >= CLICK_FRAMES or b - a == longest]
    if len(kept) < len(pieces):
        info["clicks_removed"] = len(pieces) - len(kept)
    start, end = kept[0][0] * HOP, kept[-1][1] * HOP
    info["speech_ms"] = round((end - start) * 1000 / SAMPLE_RATE)
    margin = margin_ms * SAMPLE_RATE // 1000
    cut = audio[max(0, start - margin): end + margin]
    pad_before = max(0, margin - start)                  # recording started too close to the sound
    pad_after = max(0, end + margin - len(audio))
    if pad_before or pad_after:
        cut = F.pad(cut, (pad_before, pad_after))
    return cut, info


JOIN_FRAMES = 25      # loud frames closer than 250 ms belong to the same piece
CLICK_FRAMES = 8      # a piece shorter than 80 ms is a click, not a syllable


def sound_pieces(loud_frames: list[int]) -> list[tuple[int, int]]:
    """Sorted loud frame numbers -> [(first, last + 1), ...], joining gaps under 250 ms."""
    pieces: list[list[int]] = []
    for f in loud_frames:
        if pieces and f - pieces[-1][1] < JOIN_FRAMES:
            pieces[-1][1] = f + 1
        else:
            pieces.append([f, f + 1])
    return [(a, b) for a, b in pieces]


# The speed standard, seconds per short syllable (CV); other shapes count more (labels.SHAPE_WEIGHT). Same numbers as the web app's guide table and bar
# length (web/lib/session.ts, SECONDS_PER_SYLLABLE).
SECONDS_PER_SYLLABLE = {"slow": 0.6, "normal": 0.35, "fast": 0.22}


def measure_speed(syllables: int, speech_ms: int, units: float | None = None) -> str | None:
    """slow / normal / fast: whichever standard the measured seconds per short syllable are
    closest to (boundaries halfway: above 0.475 s is slow, below 0.285 s is fast).
    units = the word's length in short syllables (labels.syllable_units); defaults to the
    syllable count. None for a single syllable, which has no speed."""
    if syllables < 2 or speech_ms <= 0:
        return None
    per_unit = speech_ms / 1000 / (units or syllables)
    if per_unit > (SECONDS_PER_SYLLABLE["slow"] + SECONDS_PER_SYLLABLE["normal"]) / 2:
        return "slow"
    if per_unit < (SECONDS_PER_SYLLABLE["normal"] + SECONDS_PER_SYLLABLE["fast"]) / 2:
        return "fast"
    return "normal"


def frame_count(n_samples: int) -> int:
    """How many 10 ms frames a recording of n_samples gives."""
    return max(1, (n_samples - WINDOW) // HOP + 1)


def mel_filterbank(n_mels=N_MELS, n_fft=N_FFT, rate=SAMPLE_RATE, f_min=60.0, f_max=7600.0):
    """[n_mels, n_fft // 2 + 1]: triangles evenly spaced on the mel scale."""
    def mel(f):
        return 2595 * torch.log10(1 + f / 700)

    def hz(m):
        return 700 * (10 ** (m / 2595) - 1)

    edges = hz(torch.linspace(mel(torch.tensor(f_min)), mel(torch.tensor(f_max)), n_mels + 2))
    bins = torch.linspace(0, rate / 2, n_fft // 2 + 1)              # 257 FFT frequencies
    lo, mid, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    rise = (bins - lo) / (mid - lo)
    fall = (hi - bins) / (hi - mid)
    return torch.clamp(torch.minimum(rise, fall), min=0)


_MEL = mel_filterbank()


def spectrogram(audio: torch.Tensor) -> torch.Tensor:
    """Samples -> log-mel spectrogram [frames, 40].

    1. Cut into 25 ms windows, one every 10 ms
    2. Hann curve on each window, pad to 512, FFT -> 257 frequencies
    3. Power (re^2 + im^2), grouped into 40 mel bands
    4. Log, so loud and quiet parts are on a similar scale
    5. Normalize: the silent margin becomes 0, the spread becomes 1,
       so padding a batch with 0 means "silence"
    """
    if len(audio) < WINDOW:
        audio = F.pad(audio, (0, WINDOW - len(audio)))
    frames = audio.unfold(0, WINDOW, HOP)                          # [frames, 400]
    frames = frames * torch.hann_window(WINDOW, periodic=False)
    spec = torch.fft.rfft(frames, n=N_FFT)                         # [frames, 257]
    power = spec.real ** 2 + spec.imag ** 2
    logmel = torch.log(power @ _MEL.T + 1e-6)                      # [frames, 40]
    silence = logmel[:MARGIN_FRAMES].mean(dim=0, keepdim=True)
    logmel = logmel - silence
    return logmel / (logmel.std() + 1e-6)


def augment(audio: torch.Tensor) -> torch.Tensor:
    """Training-time changes to the audio: speed, noise, volume.
    TODO: speed x0.9-1.1. For now: random volume and light noise only."""
    gain = torch.empty(1).uniform_(0.6, 1.2)
    noise = torch.randn_like(audio) * torch.empty(1).uniform_(0, 0.003)
    return (audio * gain + noise).clamp(-1, 1)


def spec_augment(spec: torch.Tensor, time_masks=2, time_width=8, freq_masks=2, freq_width=5):
    """Blank out a few random time strips and mel bands (set to silence = 0)."""
    spec = spec.clone()
    frames, bands = spec.shape
    for _ in range(time_masks):
        w = int(torch.randint(0, time_width + 1, ()))
        s = int(torch.randint(0, max(1, frames - w), ()))
        spec[s:s + w, :] = 0
    for _ in range(freq_masks):
        w = int(torch.randint(0, freq_width + 1, ()))
        s = int(torch.randint(0, max(1, bands - w), ()))
        spec[:, s:s + w] = 0
    return spec
