import torch

from cool_qul.audio import frame_count, load_audio, save_audio, spectrogram
from cool_qul.data import category
from cool_qul.model import SoundModel, flatten_per_slice


def test_spectrogram_shape():
    audio = torch.randn(19_840) * 0.1                      # 1.24 s
    spec = spectrogram(audio)
    assert spec.shape == (122, 40) == (frame_count(19_840), 40)


def test_wav_round_trip(tmp_path):
    audio = torch.sin(torch.arange(8000) / 10) * 0.5
    save_audio(tmp_path / "a.wav", audio)
    back = load_audio(tmp_path / "a.wav")
    assert back.shape == audio.shape
    assert (back - audio).abs().max() < 1e-3


def test_categories():
    assert [category(f) for f in (78, 100, 101, 200, 204)] == ["A", "A", "B", "B", "C"]


def test_flatten_per_slice():
    x = torch.randn(2, 128, 30, 5)
    assert flatten_per_slice(x).shape == (2, 640, 30)


def test_model_shapes_any_length():
    model = SoundModel().eval()
    for frames in (48, 122, 204):
        out = model(torch.randn(1, 1, frames, 40))
        slices = frames // 4
        assert out["consonant"].shape == (1, slices, 31)
        assert out["vowel"].shape == (1, slices, 7)
        assert out["joint"].shape == (1, slices, 38)
