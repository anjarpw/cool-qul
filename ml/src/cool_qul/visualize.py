"""
Visualizer for the spectrogram and the 32 maps of conv 1.

    python -m cool_qul.visualize recording.wav                               # waveform and spectrogram
    python -m cool_qul.visualize recording.wav --conv1                       # also conv 1 (random filters)
    python -m cool_qul.visualize recording.wav --conv1 --weights best.pt     # conv 1 with trained filters
    python -m cool_qul.visualize recording.wav --conv1 --before-relu         # negatives in red too

Saves PNG files next to the recording:
    <name>_recording.png     waveform + N x 40 spectrogram, same time axis
    <name>_conv1.png         (with --conv1) the 32 maps of conv 1, each with its 3x3 filter
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .audio import HOP, SAMPLE_RATE, load_audio, spectrogram
from .model import SoundModel


def plot_recording(audio: torch.Tensor, spec: torch.Tensor, title: str, path: str,
                   slice_ms: int = 40, margin_ms: int = 120):
    """One picture per recording:
       top:     waveform, the audio over time, with the 120 ms margins shaded
       bottom:  spectrogram [frames x 40] on the same time axis, a line every 40 ms
    """
    a = audio.numpy()
    frames, bands = spec.shape
    total_ms = len(a) / SAMPLE_RATE * 1000
    t = np.arange(len(a)) / SAMPLE_RATE * 1000

    fig = plt.figure(figsize=(max(8, total_ms / 130), 5.2))
    grid = fig.add_gridspec(2, 1, height_ratios=[1, 1.4], hspace=0.15)
    ax_wave = fig.add_subplot(grid[0])
    ax_spec = fig.add_subplot(grid[1], sharex=ax_wave)

    # waveform
    ax_wave.plot(t, a, linewidth=0.4, color="#185FA5")
    for x0, x1 in [(0, margin_ms), (total_ms - margin_ms, total_ms)]:
        ax_wave.axvspan(x0, x1, color="grey", alpha=0.15)
    peak = float(np.abs(a).max())
    ax_wave.set_ylim(-1, 1)
    ax_wave.set_ylabel("amplitude")
    ax_wave.set_title(f"{title} · {total_ms / 1000:.2f} s · peak {peak:.2f}"
                      + ("  ⚠ clipped" if peak >= 0.99 else "  ⚠ quiet" if peak < 0.05 else ""),
                      fontsize=10)
    ax_wave.tick_params(labelbottom=False)

    # spectrogram, aligned to the same time axis
    ax_spec.imshow(spec.T.numpy(), origin="lower", aspect="auto", cmap="magma",
                   extent=[0, frames * 10, 0, bands])
    for x in range(0, frames * 10, slice_ms):
        ax_spec.axvline(x, color="white", linewidth=0.3, alpha=0.35)
    ax_spec.set_xlabel(f"time (ms) · spectrogram {frames} × {bands} · "
                       f"{frames // 4} slices of {slice_ms} ms")
    ax_spec.set_ylabel("mel band")

    fig.savefig(path, dpi=130, bbox_inches="tight", format="png")  # path or file-like
    plt.close(fig)


def conv1_maps(model: SoundModel, spec: torch.Tensor, before_relu: bool = False):
    """Run conv 1 only. Returns (maps [32, frames, 40], filters [32, 3, 3])."""
    conv = model.convs[0][0]                                   # the Conv2d inside block 1
    with torch.no_grad():
        x = spec.unsqueeze(0).unsqueeze(0)                     # [1, 1, frames, 40]
        maps = conv(x)[0]                                      # [32, frames, 40]
        if not before_relu:
            maps = torch.relu(maps)
    return maps, conv.weight[:, 0].detach()                    # filters: [32, 3, 3]


def plot_conv1(maps: torch.Tensor, filters: torch.Tensor, title: str, path: str, before_relu: bool):
    """A grid of 8 x 4 maps. Each map shows time across and mel bands up, with its filter
    in the corner. Before ReLU: blue = positive, red = negative. After ReLU: zeros are white."""
    n, frames, bands = maps.shape
    cols, rows = 4, (n + 3) // 4
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.4, rows * 1.5))
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i >= n:
            continue
        m = maps[i].T.numpy()                                  # [40, frames]
        lim = max(abs(m).max(), 1e-6)
        if before_relu:
            ax.imshow(m, origin="lower", aspect="auto", cmap="RdBu", vmin=-lim, vmax=lim)
        else:
            ax.imshow(m, origin="lower", aspect="auto", cmap="Blues", vmin=0, vmax=lim)
        ax.set_title(f"filter {i + 1}", fontsize=8)
        inset = ax.inset_axes([0.0, 0.55, 0.12, 0.45])         # the 3x3 filter, top left
        f = filters[i].numpy()
        flim = max(abs(f).max(), 1e-6)
        inset.imshow(np.flipud(f), cmap="RdBu", vmin=-flim, vmax=flim)
        inset.set_xticks([]); inset.set_yticks([])
    stage = "before ReLU" if before_relu else "after ReLU"
    fig.suptitle(f"{title} · conv 1 · {n} maps of {frames} × {bands} · {stage}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("wav")
    p.add_argument("--weights", help="trained model file; without it the filters are random")
    p.add_argument("--conv1", action="store_true", help="also draw the 32 conv 1 maps")
    p.add_argument("--before-relu", action="store_true")
    a = p.parse_args()

    audio = load_audio(a.wav)
    spec = spectrogram(audio)
    base = Path(a.wav).with_suffix("")
    name = Path(a.wav).stem
    plot_recording(audio, spec, name, f"{base}_recording.png")
    print(f"audio {len(audio)} samples -> spectrogram {tuple(spec.shape)}")

    if a.conv1:
        model = SoundModel()
        if a.weights:
            model.load_state_dict(torch.load(a.weights))
        model.eval()
        maps, filters = conv1_maps(model, spec, a.before_relu)
        plot_conv1(maps, filters, name + ("" if a.weights else " (random filters)"),
                   f"{base}_conv1.png", a.before_relu)
        print(f"conv 1 {tuple(maps.shape)}")


if __name__ == "__main__":
    main()
