# isort: skip_file
# Copyright © 2023 Apple Inc.

from mlx.nn.layers.activations import CELU  # noqa: F401
from mlx.nn.layers.activations import ELU  # noqa: F401
from mlx.nn.layers.activations import GELU  # noqa: F401
from mlx.nn.layers.activations import GLU  # noqa: F401
from mlx.nn.layers.activations import SELU  # noqa: F401
from mlx.nn.layers.activations import HardShrink  # noqa: F401
from mlx.nn.layers.activations import Hardswish  # noqa: F401
from mlx.nn.layers.activations import HardTanh  # noqa: F401
from mlx.nn.layers.activations import LeakyReLU  # noqa: F401
from mlx.nn.layers.activations import LogSigmoid  # noqa: F401
from mlx.nn.layers.activations import LogSoftmax  # noqa: F401
from mlx.nn.layers.activations import Mish  # noqa: F401
from mlx.nn.layers.activations import PReLU  # noqa: F401
from mlx.nn.layers.activations import ReLU  # noqa: F401
from mlx.nn.layers.activations import ReLU2  # noqa: F401
from mlx.nn.layers.activations import ReLU6  # noqa: F401
from mlx.nn.layers.activations import Sigmoid  # noqa: F401
from mlx.nn.layers.activations import SiLU  # noqa: F401
from mlx.nn.layers.activations import Softmax  # noqa: F401
from mlx.nn.layers.activations import Softmin  # noqa: F401
from mlx.nn.layers.activations import Softplus  # noqa: F401
from mlx.nn.layers.activations import Softshrink  # noqa: F401
from mlx.nn.layers.activations import Softsign  # noqa: F401
from mlx.nn.layers.activations import Step  # noqa: F401
from mlx.nn.layers.activations import Tanh  # noqa: F401
from mlx.nn.layers.activations import celu  # noqa: F401
from mlx.nn.layers.activations import elu  # noqa: F401
from mlx.nn.layers.activations import gelu  # noqa: F401
from mlx.nn.layers.activations import gelu_approx  # noqa: F401
from mlx.nn.layers.activations import gelu_fast_approx  # noqa: F401
from mlx.nn.layers.activations import glu  # noqa: F401
from mlx.nn.layers.activations import hard_shrink  # noqa: F401
from mlx.nn.layers.activations import hard_tanh  # noqa: F401
from mlx.nn.layers.activations import hardswish  # noqa: F401
from mlx.nn.layers.activations import leaky_relu  # noqa: F401
from mlx.nn.layers.activations import log_sigmoid  # noqa: F401
from mlx.nn.layers.activations import log_softmax  # noqa: F401
from mlx.nn.layers.activations import mish  # noqa: F401
from mlx.nn.layers.activations import prelu  # noqa: F401
from mlx.nn.layers.activations import relu  # noqa: F401
from mlx.nn.layers.activations import relu2  # noqa: F401
from mlx.nn.layers.activations import relu6  # noqa: F401
from mlx.nn.layers.activations import selu  # noqa: F401
from mlx.nn.layers.activations import sigmoid  # noqa: F401
from mlx.nn.layers.activations import silu  # noqa: F401
from mlx.nn.layers.activations import softmax  # noqa: F401
from mlx.nn.layers.activations import softmin  # noqa: F401
from mlx.nn.layers.activations import softplus  # noqa: F401
from mlx.nn.layers.activations import softshrink  # noqa: F401
from mlx.nn.layers.activations import softsign  # noqa: F401
from mlx.nn.layers.activations import step  # noqa: F401
from mlx.nn.layers.activations import tanh  # noqa: F401
from mlx.nn.layers.base import Module  # noqa: F401
from mlx.nn.layers.containers import Sequential  # noqa: F401
from mlx.nn.layers.convolution import Conv1d, Conv2d, Conv3d  # noqa: F401
from mlx.nn.layers.convolution_transpose import ConvTranspose1d  # noqa: F401
from mlx.nn.layers.convolution_transpose import ConvTranspose2d  # noqa: F401
from mlx.nn.layers.convolution_transpose import ConvTranspose3d  # noqa: F401
from mlx.nn.layers.distributed import AllToShardedLinear  # noqa: F401
from mlx.nn.layers.distributed import FullyShardedModule  # noqa: F401
from mlx.nn.layers.distributed import QuantizedAllToShardedLinear  # noqa: F401
from mlx.nn.layers.distributed import QuantizedShardedToAllLinear  # noqa: F401
from mlx.nn.layers.distributed import ShardedToAllLinear  # noqa: F401
from mlx.nn.layers.distributed import fully_shard  # noqa: F401
from mlx.nn.layers.dropout import Dropout, Dropout2d, Dropout3d  # noqa: F401
from mlx.nn.layers.embedding import Embedding  # noqa: F401
from mlx.nn.layers.linear import Bilinear, Identity, Linear  # noqa: F401
from mlx.nn.layers.normalization import BatchNorm  # noqa: F401
from mlx.nn.layers.normalization import GroupNorm  # noqa: F401
from mlx.nn.layers.normalization import InstanceNorm  # noqa: F401
from mlx.nn.layers.normalization import LayerNorm  # noqa: F401
from mlx.nn.layers.normalization import RMSNorm  # noqa: F401
from mlx.nn.layers.pooling import AvgPool1d  # noqa: F401
from mlx.nn.layers.pooling import AvgPool2d  # noqa: F401
from mlx.nn.layers.pooling import AvgPool3d  # noqa: F401
from mlx.nn.layers.pooling import MaxPool1d  # noqa: F401
from mlx.nn.layers.pooling import MaxPool2d  # noqa: F401
from mlx.nn.layers.pooling import MaxPool3d  # noqa: F401
from mlx.nn.layers.positional_encoding import (  # noqa: F401
    ALiBi,
    RoPE,
    SinusoidalPositionalEncoding,
)
from mlx.nn.layers.quantized import QQLinear  # noqa: F401
from mlx.nn.layers.quantized import QuantizedEmbedding  # noqa: F401
from mlx.nn.layers.quantized import QuantizedLinear  # noqa: F401
from mlx.nn.layers.quantized import quantize  # noqa: F401
from mlx.nn.layers.recurrent import GRU, LSTM, RNN  # noqa: F401
from mlx.nn.layers.transformer import MultiHeadAttention  # noqa: F401
from mlx.nn.layers.transformer import Transformer  # noqa: F401
from mlx.nn.layers.transformer import TransformerDecoder  # noqa: F401
from mlx.nn.layers.transformer import TransformerDecoderLayer  # noqa: F401
from mlx.nn.layers.transformer import TransformerEncoder  # noqa: F401
from mlx.nn.layers.transformer import TransformerEncoderLayer  # noqa: F401
from mlx.nn.layers.upsample import Upsample  # noqa: F401
