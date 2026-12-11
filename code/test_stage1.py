import sys
from pathlib import Path
import numpy as np
import torch

# Ensure scratch library is on Python path
scratch_dir = Path("/workspace/scratch")
if str(scratch_dir) not in sys.path:
    sys.path.insert(0, str(scratch_dir))

import speech_decoding as sd
from speech_decoding.preprocessing import IEEGPreprocessor, AudioPreprocessor, WindowTransformPipeline

print("=== Testing Library Import ===")
print("Speech Decoding Library Version:", sd.__version__)

# 1. Test iEEG Preprocessor
print("\n--- 1. Testing iEEG Preprocessor ---")
C, T_raw = 64, 20480  # 64 channels, ~10 seconds at 2048 Hz
orig_fs = 2048.0
target_fs = 100.0

raw_ieeg = np.random.randn(C, T_raw).astype(np.float32)
ieeg_proc = IEEGPreprocessor(target_fs=target_fs, normalize=True)
eeg_hg = ieeg_proc(raw_ieeg, orig_fs=orig_fs)

print("Raw iEEG shape:", raw_ieeg.shape, f"({orig_fs} Hz)")
print("High-Gamma Envelope shape:", eeg_hg.shape, f"({target_fs} Hz)")
print("High-Gamma Mean:", float(eeg_hg.mean()), "Std:", float(eeg_hg.std()))
assert eeg_hg.shape[0] == C
assert eeg_hg.shape[1] == int(round(T_raw * target_fs / orig_fs))
print("iEEG Preprocessing PASS!")

# 2. Test Audio Preprocessor
print("\n--- 2. Testing Audio Preprocessor ---")
audio_fs = 48000.0
audio_samples = 48000 * 10  # 10 seconds of audio
raw_audio = np.random.randn(audio_samples).astype(np.float32)

audio_proc = AudioPreprocessor(sample_rate=audio_fs, target_frame_rate=target_fs, n_mels=80)
log_mel = audio_proc(raw_audio)

print("Raw Audio length:", raw_audio.shape, f"({audio_fs} Hz)")
print("Log-Mel Spectrogram shape:", log_mel.shape, f"({target_fs} Hz frame rate)")
assert log_mel.shape[0] == 80
print("Audio Preprocessing PASS!")

# 3. Test Integrated Transform Pipeline
print("\n--- 3. Testing Integrated Transform Pipeline ---")
pipeline = WindowTransformPipeline(eeg_target_fs=target_fs, audio_sample_rate=audio_fs, n_mels=80)
raw_window = {
    'start_s': 0.0,
    'end_s': 10.0,
    'eeg': torch.from_numpy(raw_ieeg),
    'audio': torch.from_numpy(raw_audio)
}

processed = pipeline.process_sample(raw_window, eeg_fs=orig_fs, audio_fs=audio_fs)
print("Processed Keys:", list(processed.keys()))
print("Aligned eeg_hg shape:", processed['eeg_hg'].shape)
print("Aligned log_mel shape:", processed['log_mel'].shape)

assert processed['eeg_hg'].shape[-1] == processed['log_mel'].shape[-1]
print("Time Alignment PASS!")

print("\n=== All Stage 1 Preprocessing Tests Passed Successfully! ===")
