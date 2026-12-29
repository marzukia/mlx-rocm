# Copyright © 2023 Apple Inc.

from mlx.nn.layers.activations import (
    CELU,  # noqa: F401
    ELU,  # noqa: F401
    GELU,  # noqa: F401
    GLU,  # noqa: F401
    SELU,  # noqa: F401
    HardShrink,  # noqa: F401
    Hardswish,  # noqa: F401
    HardTanh,  # noqa: F401
    LeakyReLU,  # noqa: F401
    LogSigmoid,  # noqa: F401
    LogSoftmax,  # noqa: F401
    Mish,  # noqa: F401
    PReLU,  # noqa: F401
    ReLU,  # noqa: F401
    ReLU2,  # noqa: F401
    ReLU6,  # noqa: F401
    Sigmoid,  # noqa: F401
    SiLU,  # noqa: F401
    Softmax,  # noqa: F401
    Softmin,  # noqa: F401
    Softplus,  # noqa: F401
    Softshrink,  # noqa: F401
    Softsign,  # noqa: F401
    Step,  # noqa: F401
    Tanh,  # noqa: F401
    celu,  # noqa: F401
    elu,  # noqa: F401
    gelu,  # noqa: F401
    gelu_approx,  # noqa: F401
    gelu_fast_approx,  # noqa: F401
    glu,  # noqa: F401
    hard_shrink,  # noqa: F401
    hard_tanh,  # noqa: F401
    hardswish,  # noqa: F401
    leaky_relu,  # noqa: F401
    log_sigmoid,  # noqa: F401
    log_softmax,  # noqa: F401
    mish,  # noqa: F401
    prelu,  # noqa: F401
    relu,  # noqa: F401
    relu2,  # noqa: F401
    relu6,  # noqa: F401
    selu,  # noqa: F401
    sigmoid,  # noqa: F401
    silu,  # noqa: F401
    softmax,  # noqa: F401
    softmin,  # noqa: F401
    softplus,  # noqa: F401
    softshrink,  # noqa: F401
    softsign,  # noqa: F401
    step,  # noqa: F401
    tanh,  # noqa: F401
)
from mlx.nn.layers.base import Module  # noqa: F401
from mlx.nn.layers.containers import Sequential  # noqa: F401
from mlx.nn.layers.convolution import Conv1d, Conv2d, Conv3d  # noqa: F401
from mlx.nn.layers.convolution_transpose import (
    ConvTranspose1d,  # noqa: F401
    ConvTranspose2d,  # noqa: F401
    ConvTranspose3d,  # noqa: F401
)
from mlx.nn.layers.distributed import (
    AllToShardedLinear,  # noqa: F401
    FullyShardedModule,  # noqa: F401
    QuantizedAllToShardedLinear,  # noqa: F401
    QuantizedShardedToAllLinear,  # noqa: F401
    ShardedToAllLinear,  # noqa: F401
    fully_shard,  # noqa: F401
)
from mlx.nn.layers.dropout import Dropout, Dropout2d, Dropout3d  # noqa: F401
from mlx.nn.layers.embedding import Embedding  # noqa: F401
from mlx.nn.layers.linear import Bilinear, Identity, Linear  # noqa: F401
from mlx.nn.layers.normalization import (
    BatchNorm,  # noqa: F401
    GroupNorm,  # noqa: F401
    InstanceNorm,  # noqa: F401
    LayerNorm,  # noqa: F401
    RMSNorm,  # noqa: F401
)
from mlx.nn.layers.pooling import (
    AvgPool1d,  # noqa: F401
    AvgPool2d,  # noqa: F401
    AvgPool3d,  # noqa: F401
    MaxPool1d,  # noqa: F401
    MaxPool2d,  # noqa: F401
    MaxPool3d,  # noqa: F401
)
from mlx.nn.layers.positional_encoding import ALiBi, RoPE, SinusoidalPositionalEncoding  # noqa: F401
from mlx.nn.layers.quantized import (
    QQLinear,  # noqa: F401
    QuantizedEmbedding,  # noqa: F401
    QuantizedLinear,  # noqa: F401
    quantize,  # noqa: F401
)
from mlx.nn.layers.recurrent import GRU, LSTM, RNN  # noqa: F401
from mlx.nn.layers.transformer import (
    MultiHeadAttention,  # noqa: F401
    Transformer,  # noqa: F401
    TransformerDecoder,  # noqa: F401
    TransformerDecoderLayer,  # noqa: F401
    TransformerEncoder,  # noqa: F401
    TransformerEncoderLayer,  # noqa: F401
)
from mlx.nn.layers.upsample import Upsample  # noqa: F401
