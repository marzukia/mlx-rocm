# R266 survival-control terminal

CONFIGURATION brief_md5=c01b8d0d32f2bb6fcd2f422a34faaecd; wheel_so_md5=7f741814096164ab1883328c11882965; generate_py_md5=b6d0fc6763a7cabedff830e8ea7ab1e7; cache_py_md5=b42ec192015b9ec61f8645eed49922f7.
SESSION active_card_elapsed_s=50 run_rc=1.
HARNESS=R264 probe; WINDOW=ten repetitions with cold excluded; death rates are counts, no percentage computed.

PROCESS pid=l31s1on face=llama31-8b session=1 setting=ON complete=true not_run=false valid=true death=false death_rep=None failing_byte_count=not_reported malloc_failures=0 cache_peak_bytes=8707375104 effective_cap_bytes=8589934592 evictions=[219,219,219,219,219,219,219,219,219,219] hits_total=0 inserts_total=2190 rc=0 allocator_error=none.
PROCESS pid=l31s1off face=llama31-8b session=1 setting=OFF complete=true not_run=false valid=true death=false death_rep=None failing_byte_count=not_reported malloc_failures=0 cache_peak_bytes=8707375104 effective_cap_bytes=8589934592 evictions=[219,219,219,219,219,219,219,219,219,219] hits_total=0 inserts_total=2190 rc=0 allocator_error=none.
PROCESS pid=l31s2on face=llama31-8b session=2 setting=ON complete=true not_run=false valid=true death=false death_rep=None failing_byte_count=not_reported malloc_failures=0 cache_peak_bytes=8707375104 effective_cap_bytes=8589934592 evictions=[219,219,219,219,219,219,219,219,219,219] hits_total=0 inserts_total=2190 rc=0 allocator_error=none.
PROCESS pid=l31s2off face=llama31-8b session=2 setting=OFF complete=true not_run=false valid=true death=false death_rep=None failing_byte_count=not_reported malloc_failures=0 cache_peak_bytes=8707375104 effective_cap_bytes=8589934592 evictions=[219,219,219,219,219,219,219,219,219,219] hits_total=0 inserts_total=2190 rc=0 allocator_error=none.
PROCESS pid=mistrals1on face=mistral-7b session=1 setting=ON complete=false not_run=false valid=false death=true death_rep=1 failing_byte_count=not_reported malloc_failures=4 cache_peak_bytes=8707375104 effective_cap_bytes=8589934592 evictions=[219,139] hits_total=0 inserts_total=219 rc=2 allocator_error=B-RB-REP-DIED face=mistral-7b rep=1 wall_ms=180.365 evictions=139 error=RuntimeError: [malloc_async] Unable to allocate 117440512 bytes (HBM full after cache reclaim). ts=22:40:44.840.
PROCESS pid=mistrals1off face=mistral-7b session=1 setting=OFF complete=true not_run=false valid=true death=false death_rep=None failing_byte_count=not_reported malloc_failures=0 cache_peak_bytes=8707375104 effective_cap_bytes=8589934592 evictions=[219,219,219,219,219,219,219,219,219,219] hits_total=0 inserts_total=2190 rc=0 allocator_error=none.
PROCESS pid=mistrals2on face=mistral-7b session=2 setting=ON complete=true not_run=false valid=true death=false death_rep=None failing_byte_count=not_reported malloc_failures=0 cache_peak_bytes=8707375104 effective_cap_bytes=8589934592 evictions=[219,219,219,219,219,219,219,219,219,219] hits_total=0 inserts_total=2190 rc=0 allocator_error=none.
PROCESS pid=mistrals2off face=mistral-7b session=2 setting=OFF complete=true not_run=false valid=true death=false death_rep=None failing_byte_count=not_reported malloc_failures=0 cache_peak_bytes=8707375104 effective_cap_bytes=8589934592 evictions=[219,219,219,219,219,219,219,219,219,219] hits_total=0 inserts_total=2190 rc=0 allocator_error=none.
ARM face=llama31-8b setting=ON processes_asked=2 processes_complete=2 processes_not_run=0 processes_invalid=0 deaths=0 death_repetitions=[] failing_byte_counts=[] malloc_failures=["0", "0"].
ARM face=llama31-8b setting=OFF processes_asked=2 processes_complete=2 processes_not_run=0 processes_invalid=0 deaths=0 death_repetitions=[] failing_byte_counts=[] malloc_failures=["0", "0"].
ARM face=mistral-7b setting=ON processes_asked=2 processes_complete=1 processes_not_run=0 processes_invalid=1 deaths=1 death_repetitions=[1] failing_byte_counts=["not_reported"] malloc_failures=["4", "0"].
ARM face=mistral-7b setting=OFF processes_asked=2 processes_complete=2 processes_not_run=0 processes_invalid=0 deaths=0 death_repetitions=[] failing_byte_counts=[] malloc_failures=["0", "0"].
FACE_STATUS face=llama31-8b status=UNPROVEN.
FACE_STATUS face=mistral-7b status=INSTRUMENT_FINDING.
DELETION_STATUS INSTRUMENT_FINDING.
TERMINAL run_rc=1; milliseconds_primary=true; percentages=not_computed.
