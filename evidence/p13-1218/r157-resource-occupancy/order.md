# R157 order

NO CARD. Use existing artifacts for the resource and occupancy page for kernel_sdpa_flash_wmma and kernel_sdpav_1pass. Use registers per thread, local memory per workgroup, and blocks or waves per compute unit from the compiler resource report for the wheel that ran, plus waves-per-CU arithmetic from trace grid dimensions.

Answer whether the 32,768 B per-workgroup local-memory request at flash_attention_wmma.hip:614-618 is the binding limit on blocks per CU and what would double it. Give one discriminating prediction naming the counter that must move and the expected ms-per-layer move.

Enumerate the 31-launch question as a datum: list the launches from the trace with grid dimensions and sequence position. Do not explain them; enumerate what is present.

R158 is a separate card order for the reference side only. No build is authorized by R157.
