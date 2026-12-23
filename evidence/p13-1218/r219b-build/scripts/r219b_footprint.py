import mlx.core as mx

B, H, qL, kL, D = 1, 1, 64, 64, 128
q = mx.zeros((B, H, qL, D), dtype=mx.bfloat16)
k = mx.zeros((B, H, kL, D), dtype=mx.bfloat16)
v = mx.zeros((B, H, kL, D), dtype=mx.bfloat16)
out = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / (D ** 0.5))
mx.eval(out)
print('R219B_FOOTPRINT_PROBE_COMPLETE')
