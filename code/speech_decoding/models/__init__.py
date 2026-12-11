"""Neural network architectures for speech decoding from sEEG/ECoG signals."""

from .audio_ae import SpeechAutoEncoder, SpeechEncoder, DifferentiableSpeechSynthesizer
from .ed_block import EnvelopeDetector
from .causal_temporal import CausalTemporalBlock, CausalConv1d
from .heads import SpeechParameterHead, ClassifierHead
from .full_decoder import InterpretableSEEGDecoder

__all__ = [
    "SpeechAutoEncoder",
    "SpeechEncoder",
    "DifferentiableSpeechSynthesizer",
    "EnvelopeDetector",
    "CausalTemporalBlock",
    "CausalConv1d",
    "SpeechParameterHead",
    "ClassifierHead",
    "InterpretableSEEGDecoder",
]
