"""Speech Decoding from sEEG Signals using Deep Learning Library.

Modular package for data IO, preprocessing, model architecture (ED-block, temporal, heads),
and training pipeline.
"""

from . import io
from . import preprocessing
from . import models
from . import utils

__version__ = "0.3.0"
