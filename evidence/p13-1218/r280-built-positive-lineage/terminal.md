# R280 built-positive lineage map

STATUS=BANKED_FOR_CLOUDY_REVIEW; ZERO_CARD=true; BUILD_AUTHORIZED=false; SHIPPING_WHEEL_MD5=2c9dfd4e5611b5defd39e3d745d4c95d; SHIPPING_SOURCE_HEAD=25fb6c5091e9fed0d2beae8a1b774bba15e55cca.
COUNTS present=1 absent=7 reverted=0.
METHOD=Git object content checks at product commits and the shipping head; ancestry and PR-relative diffs are recorded separately.

ROW R20b-split2; family=attention; structure=split-key x2 / R20b; classification=ABSENT; record_commit=4b7792718429bc4ef74401b2fe5d59f95b37df39; product_commit=4b7792718429bc4ef74401b2fe5d59f95b37df39; source_ancestor=false; merge_base=d4428f7d9473a36ad9015d6aa018ed0bcfb541ca.
EVIDENCE source=4b779271:mlx/backend/rocm/flash_attention_wmma.hip:40-41,116,178,444-446,1060-1070,1197-1207 | shipping=25fb6c50:mlx/backend/rocm/flash_attention_wmma.hip:106-113,698-700; forbidden identifiers have zero hits | diff_files=["mlx/backend/rocm/flash_attention_wmma.hip"].
NOTE R277 split=2 paired gain; the split-key template, partial arrays, and combine kernel are absent from the shipping source.
ROW R20b-split4; family=attention; structure=split-key x4 / R20b; classification=ABSENT; record_commit=4b7792718429bc4ef74401b2fe5d59f95b37df39; product_commit=4b7792718429bc4ef74401b2fe5d59f95b37df39; source_ancestor=false; merge_base=d4428f7d9473a36ad9015d6aa018ed0bcfb541ca.
EVIDENCE source=4b779271:mlx/backend/rocm/flash_attention_wmma.hip:40-41,116,178,444-446,1060-1070,1197-1207 | shipping=25fb6c50:mlx/backend/rocm/flash_attention_wmma.hip:106-113,698-700; forbidden identifiers have zero hits | diff_files=["mlx/backend/rocm/flash_attention_wmma.hip"].
NOTE R277 split=4 paired gain; the split-key template, partial arrays, and combine kernel are absent from the shipping source.
ROW R40i-restore; family=attention; structure=known-good restore / R40i; classification=ABSENT; record_commit=573233c96e954578636116f867351707b407f989; product_commit=573233c96e954578636116f867351707b407f989; source_ancestor=false; merge_base=ff7bb2589018cc079e375d65d5d44e89dc19fffc.
EVIDENCE source=573233c9:mlx/backend/rocm/flash_attention_wmma.hip:37,107-115,181-182,414-425,705-706,798 | shipping=25fb6c50:mlx/backend/rocm/flash_attention_wmma.hip:388-396,657,699; restore identifiers have zero hits | diff_files=["mlx/backend/rocm/flash_attention_wmma.hip"].
NOTE The restore branch is not an ancestor of the shipping head; the PR base and shipping head both carry the unconditional rescale path.
ROW R160-restored-host; family=attention; structure=restored host path / R160; classification=ABSENT; record_commit=573233c96e954578636116f867351707b407f989; product_commit=573233c96e954578636116f867351707b407f989; source_ancestor=false; merge_base=ff7bb2589018cc079e375d65d5d44e89dc19fffc.
EVIDENCE source=573233c9:mlx/backend/rocm/flash_attention_wmma.hip:37,107-115,181-182,414-425,705-706,798 | shipping=25fb6c50:mlx/backend/rocm/flash_attention_wmma.hip:388-396,657,699; restore identifiers have zero hits | diff_files=["mlx/backend/rocm/flash_attention_wmma.hip"].
NOTE The R160 restored-host structure is absent from the shipping source; no revert commit is claimed.
ROW R162-width-fix; family=attention; structure=width-fixed instantiation / R162; classification=ABSENT; record_commit=61b9b3f1d62fa8ec3e213259f033ae1e0ae1f4db; product_commit=61b9b3f1d62fa8ec3e213259f033ae1e0ae1f4db; source_ancestor=false; merge_base=ff7bb2589018cc079e375d65d5d44e89dc19fffc.
EVIDENCE source=61b9b3f1:mlx/backend/rocm/flash_attention_wmma.hip:798 | shipping=25fb6c50:mlx/backend/rocm/flash_attention_wmma.hip:698-700; the launch has five template arguments | diff_files=["mlx/backend/rocm/flash_attention_wmma.hip"].
NOTE The sixth width argument is present at R162 line 798 and absent at the shipping launch.
ROW R166-host-allocation; family=attention; structure=honest host allocation / R166; classification=ABSENT; record_commit=d0535f545fc6d311cd8778e28666f9fc1322a501; product_commit=d0535f545fc6d311cd8778e28666f9fc1322a501; source_ancestor=false; merge_base=ff7bb2589018cc079e375d65d5d44e89dc19fffc.
EVIDENCE source=d0535f54:mlx/backend/rocm/flash_attention_wmma.hip:694-697 | shipping=25fb6c50:mlx/backend/rocm/flash_attention_wmma.hip:657,699; dw_max and rescale_requested_batch have zero hits | diff_files=["mlx/backend/rocm/flash_attention_wmma.hip"].
NOTE The R166 host-allocation change is absent; the shipping source uses its R230 allocation directly.
ROW R168-q-chunk; family=attention; structure=reused Q chunk / R168; classification=ABSENT; record_commit=302af976edfd968fb74879b793f2ef7651f8d93a; product_commit=302af976edfd968fb74879b793f2ef7651f8d93a; source_ancestor=false; merge_base=d4428f7d9473a36ad9015d6aa018ed0bcfb541ca.
EVIDENCE source=302af976:mlx/backend/rocm/flash_attention_wmma.hip:181-184,239,284,649-650 | shipping=25fb6c50:mlx/backend/rocm/flash_attention_wmma.hip:106-113,178-182,698-700; REUSE_Q_CHUNK has zero hits | diff_files=["mlx/backend/rocm/flash_attention_wmma.hip"].
NOTE The R168 reused-Q-chunk branch is absent from the shipping source.
ROW R198-pin-off; family=quantised-multiply; structure=pin-off accuracy option / R198 arm 1; classification=PRESENT; record_commit=0be103d1eab70736ca2d424ebb7d0e6abe6b5aa2; product_commit=4149b57fe13e6d1d4c5fc95b1d0b39acdf3b0277; source_ancestor=false; merge_base=d4428f7d9473a36ad9015d6aa018ed0bcfb541ca.
EVIDENCE source=4149b57:mlx/backend/rocm/gemms/hipblaslt_gemm.cpp:394-411,988,1134-1155; record head 0be103d1 is the R198 evidence commit | shipping=25fb6c50:mlx/backend/rocm/gemms/hipblaslt_gemm.cpp:394-411,988,1134-1155; the same kill-switch and call sites are present | diff_files=[].
NOTE PRESENT: the pin-off option is inherited from the shared base; the R198 record commit is not the product commit. The wheel-a88cdb build stamp maps to product commit 4149b57 in R277's build ledger.
