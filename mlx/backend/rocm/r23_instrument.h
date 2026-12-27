// Copyright © 2025 Apple Inc.

#pragma once

#include "mlx/api.h"

#include <cstddef>
#include <cstdint>

extern "C" {
MLX_API void mlx_r23_reset();
MLX_API void mlx_r23_start();
MLX_API void mlx_r23_stop();
MLX_API void mlx_r23_dump(const char* path);
MLX_API void mlx_r23_record_eval();
MLX_API void mlx_r23_record_launch();
}
