# R175 confirmations

R169 ROUTE RETRACTION: `r153-exactness-addendum.json` already records `a4610e96484f84e87df6496c490e4719617e9577949d53b6532dc0a827bdb6ee` as the fused-unpack route's candidate logits on a different wheel and day. The digest R169 printed is the ROUTE, not proof of wheel drift. The answer was already in the repo; the cope class is an unread bank, not a missing measurement.

ADD_TEMPORARY DEFECT: `mlx/backend/rocm/allocator.cpp:103-104` states that stream-ordered `hipMallocAsync`/`hipFreeAsync` recycling is Default OFF on ROCm and that the host BufferCache is the recycle path. The tracked R169 records `r169-flag0.json` and `r169-flag1.json` have identical flag-0 and flag-1 stream and logits. Exactness therefore PASSED on the defective build, proving that bit-exactness alone cannot catch the lifetime class.

ARTIFACTS: `r153-exactness-addendum.json`, `r169-flag0.json`, and `r169-flag1.json` are copied beside this card. The allocator source remains at `mlx/backend/rocm/allocator.cpp:103-104`.
