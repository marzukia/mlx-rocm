# R266 survival-control terminal

CONFIGURATION brief_md5=c9bd2479dc017fc0db3d368403a5bf3c; wheel_so_md5=7f741814096164ab1883328c11882965; generate_py_md5=b6d0fc6763a7cabedff830e8ea7ab1e7; cache_py_md5=b42ec192015b9ec61f8645eed49922f7.
SESSION active_card_elapsed_s=14 run_rc=1.
HARNESS=R264 probe; WINDOW=ten repetitions with cold excluded; death rates are counts, no percentage computed.

PROCESS pid=l31s1on face=llama31-8b session=1 setting=ON complete=true death=false death_rep=10 failing_byte_count=not_reported malloc_failures=0 cache_peak_bytes=8707375104 effective_cap_bytes=8589934592 evictions=[219,219,219,219,219,219,219,219,219,219] hits_total=0 inserts_total=2190 rc=2 allocator_error=none.
PROCESS pid=l31s1off face=llama31-8b session=1 setting=OFF complete=true death=false death_rep=10 failing_byte_count=not_reported malloc_failures=0 cache_peak_bytes=8707375104 effective_cap_bytes=8589934592 evictions=[219,219,219,219,219,219,219,219,219,219] hits_total=0 inserts_total=2190 rc=2 allocator_error=none.
PROCESS pid=l31s2on face=llama31-8b session=2 setting=ON complete=false death=true death_rep=load failing_byte_count=not_reported malloc_failures=not_reported cache_peak_bytes=missing effective_cap_bytes=missing evictions=[] hits_total=0 inserts_total=0 rc=missing allocator_error=none.
PROCESS pid=l31s2off face=llama31-8b session=2 setting=OFF complete=false death=true death_rep=load failing_byte_count=not_reported malloc_failures=not_reported cache_peak_bytes=missing effective_cap_bytes=missing evictions=[] hits_total=0 inserts_total=0 rc=missing allocator_error=none.
PROCESS pid=mistrals1on face=mistral-7b session=1 setting=ON complete=false death=true death_rep=load failing_byte_count=not_reported malloc_failures=not_reported cache_peak_bytes=missing effective_cap_bytes=missing evictions=[] hits_total=0 inserts_total=0 rc=missing allocator_error=none.
PROCESS pid=mistrals1off face=mistral-7b session=1 setting=OFF complete=false death=true death_rep=load failing_byte_count=not_reported malloc_failures=not_reported cache_peak_bytes=missing effective_cap_bytes=missing evictions=[] hits_total=0 inserts_total=0 rc=missing allocator_error=none.
PROCESS pid=mistrals2on face=mistral-7b session=2 setting=ON complete=false death=true death_rep=load failing_byte_count=not_reported malloc_failures=not_reported cache_peak_bytes=missing effective_cap_bytes=missing evictions=[] hits_total=0 inserts_total=0 rc=missing allocator_error=none.
PROCESS pid=mistrals2off face=mistral-7b session=2 setting=OFF complete=false death=true death_rep=load failing_byte_count=not_reported malloc_failures=not_reported cache_peak_bytes=missing effective_cap_bytes=missing evictions=[] hits_total=0 inserts_total=0 rc=missing allocator_error=none.
ARM face=llama31-8b setting=ON processes_asked=2 processes_complete=1 deaths=1 death_repetitions=["load"] failing_byte_counts=["not_reported"] malloc_failures=["0", "not_reported"].
ARM face=llama31-8b setting=OFF processes_asked=2 processes_complete=1 deaths=1 death_repetitions=["load"] failing_byte_counts=["not_reported"] malloc_failures=["0", "not_reported"].
ARM face=mistral-7b setting=ON processes_asked=2 processes_complete=0 deaths=2 death_repetitions=["load", "load"] failing_byte_counts=["not_reported", "not_reported"] malloc_failures=["not_reported", "not_reported"].
ARM face=mistral-7b setting=OFF processes_asked=2 processes_complete=0 deaths=2 death_repetitions=["load", "load"] failing_byte_counts=["not_reported", "not_reported"] malloc_failures=["not_reported", "not_reported"].
FACE_STATUS face=llama31-8b status=DELETION_NOT_SAFE.
FACE_STATUS face=mistral-7b status=DELETION_NOT_SAFE.
DELETION_STATUS NOT_SAFE_CONDITIONAL_RETURNS.
TERMINAL run_rc=1; milliseconds_primary=true; percentages=not_computed.
