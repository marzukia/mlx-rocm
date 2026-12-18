# evidence manifest index (the coverage scheme, cloudy ruling 12-18: one index line per dir - dir, file count, nested-manifest digest - so coverage is checkable in one read; the per-file md5s live in each dir's nested manifest (new dirs: the verifying nested manifests; older dirs: the per-file section below), verified from the commit per the C15 check step: md5sum -c against a git-archive extraction of the branch tip, never the box-side one)
cap-test-1218 | files=6 | nested_md5=d3cf6d2a15f48cc18d3fd2ef131b45b2
ebar-1218 | files=29 | nested_md5=a1cdbd8b9e7dd70ecc9449025319ef23
ebar-d-1218 | files=10 | nested_md5=5c659bdc1dd73df9eb26e45c4312410f
erun-1218 | files=16 | nested_md5=6e7bf3aa561b49b3d990ff44f654a243
full-A-df180e6-1212 | files=9 | nested_md5=a63368b4cc1d2b73398841862a7b58e1
g1-1218 | files=17 | nested_md5=53adc02532233ea96764468aaaa2405e
g1b-1218 | files=24 | nested_md5=f96b86cfae8b4156114987e37a0acea9
g2b2-1218 | files=23 | nested_md5=a11064c802a1d7fefa70490ea679e77b
gauntlet_k2f-1217 | files=9 | nested_md5=bf97d03f261884f22bd32fab00f59795
l31ab-1218 | files=5 | nested_md5=c54aee8c1918efea565b55a875bb3946
neutrality-1218 | files=7 | nested_md5=ec2fc77ecc22b33c429284c971cd4e6b
w1bat-1218 | files=15 | nested_md5=c869b8ba08e0df3bb4b1f3871e723e40
w1val-1218 | files=18 | nested_md5=817b095ecaf536a99bd94b06770cde22
w2-1218 | files=4 | nested_md5=2c05c8926cea80a6fbe9a516bc3d2049
w3-1218 | files=2 | nested_md5=cb283f27f58db4e670ffc943d01cb6f2
w4-1218 | files=8 | nested_md5=c88f598f8cb07f8f73e39590f8dff6a3

# per-file section (the pre-scheme entries, all 177 verified 12-18)
a3942621f76ca886512371e9b4574124  ./cap-test-1218/churn_a_build.log
b9e63132b6f83dd182e19a74ea5b9706  ./cap-test-1218/churn_a_probe.out
5a998c9c311af83887accbe3c7bff67f  ./cap-test-1218/peak_baseline.raw
fd4d99b8a4e4abaea19e7a520fe5a9b6  ./cap-test-1218/peak_raised.raw
d52bf3b4af794cbfba0d30e04a4c4a41  ./cap-test-1218/run_baseline.log
57eeff9bf5e77f3a668d1cec4aa36018  ./cap-test-1218/run_raised.log
d71ddb046c7564804064cefa0f0b58ed  ./ebar-1218/ebar_driver.py
f3b4276f3a7a558e5caed131b43582eb  ./ebar-1218/ebar.out
b6a856bd4e6c8eb72b064045be863b58  ./ebar-1218/ebar_run.sh
63f6441334d9035347994ad29a75a18e  ./ebar-1218/ebar_streams.py
41664e5804c727bbc6552e9d6ef4ac4d  ./ebar-1218/fa-llama31-1.log
c95ac0f25fe38bab776cf00ca7ec6554  ./ebar-1218/fa-llama31-2.log
57234bd08145d1413077aba85fa29875  ./ebar-1218/gemma-4-e4b.json
fb120c627b5b7c12380be744c705f21d  ./ebar-1218/gemma-4-e4b.log
9346bf104e12d3f73aec31c722cffe91  ./ebar-1218/llama31-8b.json
acc44717a835c2e513b5483fc7ac676b  ./ebar-1218/llama31-8b.log
da4d2244e78d7039c297fd933013c22a  ./ebar-1218/llama32-3b.json
a72be7c68d4829d77b2b36ad1b28576f  ./ebar-1218/llama32-3b.log
a1cdbd8b9e7dd70ecc9449025319ef23  ./ebar-1218/MANIFEST.md
1891260decf72fcf5d1ed8ee78c29990  ./ebar-1218/mistral-7b.json
64aa887d38d9cdb620ed383b5ec2f0f0  ./ebar-1218/mistral-7b.log
d06d7161dad769e9df79de6715becae5  ./ebar-1218/nemotron-e4b.json
49122d5cf846bdd26e383ed586865567  ./ebar-1218/nemotron-e4b.log
1997829a27de5ff4b9d2814b7cd3f7ed  ./ebar-1218/phi4-mini.json
c76677f6f34b62861cddb3cc156f0a13  ./ebar-1218/phi4-mini.log
986062779fd78f196746da6ba11a84aa  ./ebar-1218/qwen35-4b.json
603f8ba1aa35263758772bf4f1d0f7ee  ./ebar-1218/qwen35-4b.log
b741241a426e7fd7938464eb37efda47  ./ebar-1218/streams-llama32-3b.json
6e119fbee947ef9f5e610ef375ca9197  ./ebar-1218/streams-llama32-3b.log
69687f1ebffd83b320ce874cda374f02  ./ebar-1218/streams-mistral-7b.json
a75e2f9eda03eef9a6c0dc13d0fa5733  ./ebar-1218/streams-mistral-7b.log
a1c02a993c47a66c47b6fc2847564843  ./ebar-1218/streams-phi4-mini.json
255ca4dae53ce3ca700009eaca5f81c2  ./ebar-1218/streams-phi4-mini.log
1a83896cbf94f65626362f2c0ea6c878  ./ebar-1218/streams-qwen35-4b.json
f8da4e902a799cf76e6a5005f43e9adc  ./ebar-1218/streams-qwen35-4b.log
d459a5b84afb30e95adaaf723ceaf0ba  ./ebar-1218/wheel-md5.txt
caaa3d6ad5d7a5346a1dafbc4f5cc6ad  ./ebar-d-1218/ebar_d_gemma.py
b3946434085df88527ae5e2ae2da877f  ./ebar-d-1218/ebar_d_nemotron.py
c07ee47226a3708320d6fd9d9b2ae2aa  ./ebar-d-1218/ebar_d_run.sh
5a9051287a08eea257665c2067fda5b6  ./ebar-d-1218/ebar_d_watcher.sh
027272cdf7e2837f4e0b9657d8b0c37b  ./ebar-d-1218/gemma.json
49e3f51532401f610c84351fa80b86b2  ./ebar-d-1218/gemma.log
5c659bdc1dd73df9eb26e45c4312410f  ./ebar-d-1218/MANIFEST.md
62ef297b2458cb14602bf4e78b6109ed  ./ebar-d-1218/nemotron.json
4165c175e736ac0cd79fccee8bc14935  ./ebar-d-1218/nemotron.log
5638ec11c95bbaaede83732be11dca6a  ./ebar-d-1218/watcher.out
d459a5b84afb30e95adaaf723ceaf0ba  ./ebar-d-1218/wheel-md5.txt
3ef832f1de020b3b43a647a4e3fbc186  ./erun-1218/bfix_e1.py
e4e67338e2d67f71bd9beff5c4e8528c  ./erun-1218/build.log
ce70046dc9c12b378bfbeae7d05283ab  ./erun-1218/e1b.json
520988567fe2cadbce11a034338fc139  ./erun-1218/e1b.log
48e915bc158f4c9c24d1043f8b456ad3  ./erun-1218/e1.json
860243c80356718693216fcd3a5d9942  ./erun-1218/e1.log
d9c5a8c57a70282a1626d641ce8eb173  ./erun-1218/e2.json
317ffe7cc570aa8f98cbdd7c7d764938  ./erun-1218/e2.log
e5cc827c5a76f1a7a2e6eb2b017a2437  ./erun-1218/e3-llama31-1.log
b925cfacabde594ee2f2724582a0d44f  ./erun-1218/e3-llama31-2.log
062b1e4e76f8b8b5fd1380d65d000cc3  ./erun-1218/erun_e1.py
36d1b9601a9add5684a7cfa60695d3ac  ./erun-1218/erun_e2.py
14e2570b06863e19c2f2e542aa9b1803  ./erun-1218/erun_e3_driver.py
62e46ef59bd52ae78407fc7c13d8d777  ./erun-1218/erun.out
5c538933839d4b290b90200856d2b4e3  ./erun-1218/erun_run.sh
6e7bf3aa561b49b3d990ff44f654a243  ./erun-1218/MANIFEST.md
d459a5b84afb30e95adaaf723ceaf0ba  ./erun-1218/wheel-md5.txt
0716102364fd86f7cf83092477b6ac94  ./full-A-df180e6-1212/report.md
cb8d5ec4cd12628177408c3cb68a9cc7  ./full-A-df180e6-1212/run-manifest-gemma-4-e4b.json
5d7e6198c6a40997ab1de37002820811  ./full-A-df180e6-1212/run-manifest-llama31-8b.json
fc0caee3f21531045b8353962ddda11c  ./full-A-df180e6-1212/run-manifest-llama32-3b.json
33b20089b00a3ec9905c9dd460d884a3  ./full-A-df180e6-1212/run-manifest-mistral-7b.json
1b71db10cd73e2b81bb9d175558d64b4  ./full-A-df180e6-1212/run-manifest-nemotron-e4b.json
380f76c7c681bee07c58d52f395b818a  ./full-A-df180e6-1212/run-manifest-phi4-mini.json
2ecc59f1604215ccd5c219618a7535ee  ./full-A-df180e6-1212/run-manifest-qwen35-4b.json
676eef8d27bf2273de2192a2bd87d829  ./full-A-df180e6-1212/slices.jsonl
2f225d8447e892ce43e1ecb266aeb4ee  ./g1-1218/g1_driver.py
189280beba7bf5fbad48438b6a715b1a  ./g1-1218/g1-llama32-0.json
23ca2b95ef7e2f2b4eddb47d5dc09755  ./g1-1218/g1-llama32-1.json
e9e14afe41f0575ea797f2a1b8915e33  ./g1-1218/g1-llama32-1.log
190ec0b47a00569a88c49f3347346fd9  ./g1-1218/g1-llama32-2.json
bc70820bf166b8eccbc02680be9259b5  ./g1-1218/g1-llama32-2.log
a1e6f88ef780f3c70cb9e2d4961cc0b7  ./g1-1218/g1-llama32-3.json
d9ccb663ad05fd3b8a6a19257fb16c24  ./g1-1218/g1-llama32-3.log
6eb37d604b3138bacc5759d2037d84cc  ./g1-1218/g1-llama32-4.json
62bb12427e44fef390b0ea850c4b73fa  ./g1-1218/g1-llama32-4.log
25efa035486282efdaa53f4d1ef41171  ./g1-1218/g1-llama32-5.json
329c66152d066b6068fa878761bb5bdb  ./g1-1218/g1-llama32-5.log
1b7b7ece4d2b10f0019f3e80a0052241  ./g1-1218/g1-llama32-6.json
6ca5c068bb626fddfab7ec4b4211d936  ./g1-1218/g1-llama32-6.log
60d4a037cb34d5bbaf09301461d331de  ./g1-1218/g1.out
2a57260cf0167688ddc358f0625e23d6  ./g1-1218/g1_run2.sh
afabc7b4346bbeca75193f44a24070a5  ./g1-1218/g1_run.sh
53adc02532233ea96764468aaaa2405e  ./g1-1218/MANIFEST.md
41941091ae72705969f094285cddb191  ./g1b-1218/g1b.out
f573011ab007e5d9d1f510c46a2ffaa6  ./g1b-1218/g1-llama32-10.json
8cbe3c3d149a3c9376f43594faf0d9b4  ./g1b-1218/g1-llama32-10.log
69ed859bac6c348c68a4f8b26cf81efc  ./g1b-1218/g1-llama32-11.json
e2974d2339d6f015487258f305515814  ./g1b-1218/g1-llama32-11.log
965f81cf25cbe289b203aeb49fa3c8e9  ./g1b-1218/g1-llama32-12.json
482097a901ec6a96f3bd9e9315b116f3  ./g1b-1218/g1-llama32-12.log
3bf8bfc2936aa488120244deec8b7e25  ./g1b-1218/g1-llama32-13.json
2918e73f6c740097fe63da28c60a70c2  ./g1b-1218/g1-llama32-13.log
823ddf249ede3d3478bd1355fa541734  ./g1b-1218/g1-llama32-14.json
cedc151f2d1227930af904ba1e46486c  ./g1b-1218/g1-llama32-14.log
b93b22a63db9c85b92ed89708182c2f2  ./g1b-1218/g1-llama32-15.json
047043c2dd98459b9bb9aa757f9d397f  ./g1b-1218/g1-llama32-15.log
a15e092efc3d323fe06496cfd6dc4ec6  ./g1b-1218/g1-llama32-16.json
a588a94355645e45039d388aa164181f  ./g1b-1218/g1-llama32-16.log
3974e17d219d6b875eccc433547e1510  ./g1b-1218/g1-llama32-17.json
6a3f822380a159b822b47d7e14d21261  ./g1b-1218/g1-llama32-17.log
77dbd5377adbd6499868796ca6028e37  ./g1b-1218/g1-llama32-7.json
2a00e9a4e0f95f60da3c27da841c4532  ./g1b-1218/g1-llama32-7.log
a9bd82ae541dd40e832f14f826492e10  ./g1b-1218/g1-llama32-8.json
1bfd171d1c8b02d70a557ca0e1315ac2  ./g1b-1218/g1-llama32-8.log
a6afd857273cb68552afbf2be87a7ffe  ./g1b-1218/g1-llama32-9.json
f0fb10000a9646fae9bd5a02a402fa14  ./g1b-1218/g1-llama32-9.log
4d706ca0074e836c690cfb670e79fd3c  ./g1b-1218/g1_run3.sh
f96b86cfae8b4156114987e37a0acea9  ./g1b-1218/MANIFEST.md
3587aee956809380f33832a5fcecb139  ./gauntlet_k2f-1217/report.md
ff0698c755c6a4e40afc7943160c3fc0  ./gauntlet_k2f-1217/run-manifest-gemma-4-e4b.json
6d3daf9a9e87701e4483f1df406fc122  ./gauntlet_k2f-1217/run-manifest-llama31-8b.json
0235792ef38766c77915271e17a04496  ./gauntlet_k2f-1217/run-manifest-llama32-3b.json
7bc9e50602e5938f438a6fee7bb28d50  ./gauntlet_k2f-1217/run-manifest-mistral-7b.json
18c98ce26a44f89f79b69f88490a537c  ./gauntlet_k2f-1217/run-manifest-nemotron-e4b.json
3808fdb5772b67ea4f1cd097639abc39  ./gauntlet_k2f-1217/run-manifest-phi4-mini.json
c6dff64c359de9d548ab39972a3ea327  ./gauntlet_k2f-1217/run-manifest-qwen35-4b.json
05647b07f8123294181bda638ad8a282  ./gauntlet_k2f-1217/slices.jsonl
afa21c04ac677e61b6d843a1ca77c4c4  ./l31ab-1218/default.log
420ebaba9a1a8a9efe8c1310f2f5d03f  ./l31ab-1218/l31ab.out
bbdcc28b65626bb51a1a56d6cd279e4d  ./l31ab-1218/llama31-8b.default.json
b0eda0fcdab8aeed3c3f8adad30a2e72  ./l31ab-1218/llama31-8b.nocache.json
58680f435f5e0899f72d57dbab0574b8  ./l31ab-1218/nocache.log
f5f42018d8c492f21afbcf13c022308b  ./w1bat-1218/gemma-4-e4b.json
be8136bc731effdb3602f0e5c4ae68c6  ./w1bat-1218/gemma-4-e4b.log
c7f73010902cfa7e6ae25d4129b95f60  ./w1bat-1218/llama31-8b.json
88ed2ed6dd92a233f6022b9bae0b3c89  ./w1bat-1218/llama31-8b.log
14a128495dafbc184d27b206fd02e0d5  ./w1bat-1218/llama32-3b.json
276f5d65c3c68c605741068c03025f8b  ./w1bat-1218/llama32-3b.log
1cf1e94088d3c1b33cb0b719a18102ba  ./w1bat-1218/mistral-7b.json
368c8266e617d6bfd50a3d58c85f32a3  ./w1bat-1218/mistral-7b.log
6b8e97f4e88f09d6330198215fb7f224  ./w1bat-1218/nemotron-e4b.json
9079eaff2e3cc88fba8ca5032b5632ca  ./w1bat-1218/nemotron-e4b.log
361b580ea3476478c2d1c9080e2f8686  ./w1bat-1218/phi4-mini.json
d0f3a7df729b372bc46c41760c666670  ./w1bat-1218/phi4-mini.log
0d8e1606b562b94c8534ca3ec3016358  ./w1bat-1218/qwen35-4b.json
cbe1c8dd7bcc48d6d8bbeb25fb75cc8b  ./w1bat-1218/qwen35-4b.log
8e9b1cefa1ebc9065ec648e07a6be9d1  ./w1bat-1218/w1bat.out
fa9d5b529d8eca8b29f6a2164fdcd521  ./w1val-1218/capdefault/llama32-3b.json
73449e01cb556de3470042ec42dc5367  ./w1val-1218/capdefault_llama32-3b.log
597851a2ebf5191b227c5c72f9416ac6  ./w1val-1218/capdefault/mistral-7b.json
f18879fb596673d54f2619a75917be4f  ./w1val-1218/capdefault_mistral-7b.log
36192f4fb6d11d621561b93883e03b06  ./w1val-1218/capdefault/phi4-mini.json
0fde86a2050dd5e899c6814c5167bc84  ./w1val-1218/capdefault_phi4-mini.log
de8af97fa5c361030350cb8a5a1c570b  ./w1val-1218/capdefault/qwen35-4b.json
cdda84bfe63e2be0aa732659cc55c5f2  ./w1val-1218/capdefault_qwen35-4b.log
709e45f2cfc6385164f2eb58527749f1  ./w1val-1218/raised/llama32-3b.json
2ae26ad5f32bf400cb410670e04578cd  ./w1val-1218/raised_llama32-3b.log
5a1f7cd5ca9644d712d3e3d8e553f743  ./w1val-1218/raised/mistral-7b.json
ba8cca8473b49a36906e61e4e7654bfc  ./w1val-1218/raised_mistral-7b.log
e83b46ddd91e47cbbaa23fba6cf2a6f7  ./w1val-1218/raised/phi4-mini.json
8c9f654dbb4ae08b7743bf6098a8fb60  ./w1val-1218/raised_phi4-mini.log
46b7c9520ada2117099aad96c3d4ea05  ./w1val-1218/raised/qwen35-4b.json
365fc6cc9c0785ac61008ea576fa5388  ./w1val-1218/raised_qwen35-4b.log
34b6a904c1641368eff3f71f0b17a1ba  ./w1val-1218/w1val.out
b33b3e859a4119a75fec936c6adb7ecc  ./w1val-1218/words-moved-1218.txt
15643a2d4f15e7225939d353cf6930b3  ./w2-1218/w2gemm.out
6b2c593819232dd4c2d8efad694f69b6  ./w2-1218/w2gemm.py
f7386bc3ffec655cfe20a371f684d8c2  ./w2-1218/w2probe.out
9557b50d462c33ff32c9bbc999314b06  ./w2-1218/w2probe.py
fe15074ba70cfa1a08ae732426b898a7  ./w3-1218/w3decode.out
a74fd412ca68446ad0e59f86b5bb8534  ./w3-1218/w3decode.py
a92231b8d41169d48b4c956346d9d0d5  ./w4-1218/repro_a_gemma.log
09be8ca93d10b4786815a1559b70e205  ./w4-1218/repro_b_gemma.log
8de9f59f5e2523a51d6f9659fd56a4e6  ./w4-1218/repro_b_nemotron.log
26b986d39029935e8474c3ce77b2adae  ./w4-1218/repro_b_qwen35.log
116d97fb8513f6a880f9a9da3f336d3a  ./w4-1218/w4repro_a.py
e1526e96b9d4d484c4dff1f5da12543b  ./w4-1218/w4repro_b.py
6d1c77c1731d999c96d1f69506ddbdd2  ./w4-1218/w4repro.out
70f024bc59c80f02b424c1375a51b729  ./w4-1218/w4repro_run.sh
