# r41b-diverge-routed terminal
ATTEMPT status=DIVERGENCE_ROUTED_COMPLETE rc=0 start=2026-12-19T21:45:05Z done=2026-12-19T21:45:10Z elapsed_s=5.0
PROVENANCE engine_commit=31b6741fec369e0e740138a47d4689c8bc979e2e so_md5=948ec28b6eb0874422b52f65b7909d60 probe_source_commit=70ff5ebf63fc3f860d12f5c9c569b8edd96f700d probe_md5=028b15d0c7ae70d85161bc50e5701bbb wheel_so_md5=948ec28b6eb0874422b52f65b7909d60 prompt_sha256=959d99f84f4fb30807e7cc42b3a0c3a5e4221875710801710baebb16e56200da
OUTPUT_GATE status=None token_stream_match=None logits_checksum_match=None routed_stream_sha=None reference_stream_sha=None routed_logits_sha256=None reference_logits_sha256=None
MEASURED actual=1 expected=1 complete=True stop_reason=None median_all_ms=1804.676781 median_reps_1_8_ms=None min_ms=1804.676781 max_ms=1804.676781
BOARD NOT_RUN_PENDING_CLOUDY_RULING speed_claim=DIVERGENCE_TEST_NO_SPEED_CLAIM
REP rep=0 wall_ms=1804.676781 hits=125 inserts=0 evictions=0 path_counts={"gemm:pipe": 125, "qmm:DEQUANT": 125, "qmm:DEQUANT-EMM": 125, "qmm:QMV": 16512} stream_sha=7cfe35c721fb07e1 logits_sha256=47b6b54dc97deff642cdeaf8fe674af5cc966e10b92bda88345ec82cf4f87571 token_count=128 error=None
