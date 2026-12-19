# r12a6 manifest (md5; the manifest itself is excluded from verification)
0248f7428c40624e820b2a3450ee0be0  phi4_r12a6_FULL.log
0c48064507bd5fb1257faa5e67de9b22  phi4_r12a6_KVSET.log
12bac95359bc274d6f8489c3a484007e  phi4_r12a6_RMSNORM.log
1cb07ba712eb4ae1ce897ac76aaaf797  session.log
1d83750791fbd705d634402e062732ce  phi4_r12a6_NOKVSET.log
2618d5391dfc5e4ac3e0490854d079d0  phi4_r12a6_NOSWIGLU.log
2ba56584239b89e015adc7ea92f6f1bc  phi4_r12a6_NORMSNORM.log
412bd2804d4e9ac8174c90ef022504ed  phi4_r12a6_REF.log
4632312b37ad2b9be7cf381d6d6c919c  phi4_r12a6_DEQUANT.log
6ad3d0e99fa55c6e8717ff53442a9e25  phi4_r12a6_NODEQUANT.log
72dd940b9393d85f604223bcceed82f4  phi4_r12a6_ROPE.log
77fede36382542be3b3d1be984443dee  phi4_r12a6_NOGEMM.log
87e4f85b9c62fb9df46da8ddcfa71975  phi4_r12a6_ATTN.log
9541d7007474fd6d5dafdda5b0f4fbb1  phi4_r12a6_NOROPE.log
9ba3e8833a928c58f263f624c63746a1  phi4_r12a6_NOKVGET.log
a46650f3fd5210fd3516760de0e3b9e0  phi4_r12a6_NOADD.log
b33b68b16ecf167db2d200c7d16e547a  phi4_r12a6_ADD.log
ba4c774aeb978911efcc9cff0cea3d30  phi4_r12a6_NOLMHEAD_M.log
c43e57405eff059a0772b8c1acce8b18  phi4_r12a6_LMHEAD_C.log
ca9517774dcd4d594281d34015430cfa  phi4_r12a6_LMHEAD_M.log
d204ca4cdeeb133cf66b32b5a34a4dd7  phi4_r12a6_NOLMHEAD_C.log
d52d454f53c265a947b27a413ddc4cc4  phi4_r12a6_GEMM.log
d6ee95fa5403066ca78c12d008add779  phi4_r12a6_DUMMY.log
d73b61751a52d68132ba1d83b86f0569  phi4_r12a6_NOATTN.log
d840ac85fe8802d0698d3db13dee1e7a  phi4_r12a6_SWIGLU.log
df503b168cd2f3e98cf12adb4734cf7f  phi4_r12a6_KVGET.log
# LABEL CORRECTION (the cloudy ROUND 16 record-only item, the NORMSNORM mis-label fixed):
# phi4_r12a6_NORMSNORM.log is NOT a distinct "NORMSNORM" class - its B-0-START reads mode=EXCLUDE cls=RMSNORM: it is the RMSNORM-class no-op placeholder (EXCLUDE) arm. The WALL-NORMSNORM tag is the runner's NO-op prefix colliding with the class name. Its stream sha 42d93de247add784 != the REF dec10da56294b833 (the a6 EXCLUDE wrapper signature defect class, named in the a6 attempt record). phi4_r12a6_RMSNORM.log is the real RMSNORM arm (mode=PERCLASS cls=RMSNORM, WALL-RMSNORM 15.4063 ms, sha = REF dec10da56294b833).
