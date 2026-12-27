# Cloudy R27 ruling and R28 authorisation

STATUS: R27_PRICING_REJECTED; CORRECTED_FAMILY_STATE_BANKED; R28_AUTHORISED.

PROVENANCE: Cloudy's full fleet ruling at 2026-12-21 11:26:43Z, checked against the banked R27 artifacts at d04656d. Cloudy's four-fetch record leg passed: git-archive extraction, 6/6 MD5 checks, zero operator-family leak hits, and an explicit FILE-COUNT scope line.

CORRECTIONS: member (b) is BUILT_NEGATIVE, not unbuilt. R18 built MLX_ROCM_ATTENTION_M128 on wheel 504767f4496259539d95da3abd2f7612; median paired saving was -2.1617149468511343 ms and profiled attention moved from 27.772930 to 32.610491 ms. Its 13.860000000 ms price came from the retired linear-block-scaling model and its premise was false. Member (e) is also BUILT_NEGATIVE, not unbuilt. R20b measured split=2 at +1.319705042988062 ms and split=4 at +1.9120610086247325 ms, with wall_bar_met=False; the split family is closed. Its 12.879163602 ms price used the same linear model and over-predicted by 9.76x on split=2 and 6.74x on split=4.

MEMBER PRICING: members (a) and (c) print the identical 6.838355751 ms price from one R15 full S+V+K traffic table, and (d) prints 4.273972344 ms from another slice of that table. These are re-quotes of the closed memory-pipeline family, not independent member prices.

CORRECTED FAMILY STATE: built and measured under the 8 ms bar are key-tile x2 (-2.711 / -4.246 ms), M128 (-2.162 ms), and split x2 (+1.320 ms) / x4 (+1.912 ms). Priced under the bar are rescale traffic at 6.838 ms and store width at 4.274 ms. The two unbuilt ceilings sum to 11.112328 ms and overlap because they use one traffic table. The attention inner-loop family as priced cannot reach the 17.80 ms gate need. No member is unjudged-but-promising.

NEW LAW: a member that already has a measured wall may never be re-priced by a paper model; the wall wins, always. Linear block scaling has no magnitude credit. Its predictions missed by 16.021715 ms with a sign flip and by 9.76x. It may order candidates, never price them. This is the third resurfacing, and the law prevents a fourth.

R28 AUTHORISATION: stop pricing and measure the mechanism. Use one instrumented build and one run, with a four-minute card cap and an expected two-step card. Place globaltimer phase stamps inside kernel_sdpa_flash_wmma at four boundaries: K/V tile staging, matrix accumulation loop, softmax/rescale pass, and O store. Run the graded phi4-mini shape on the current wheel with a flag-off control in the same session. Write one result file per run and a manifest.

PRE-REGISTERED GATES: each gate must first be shown failing on a planted bad case. Gate (i) requires the four phases to sum to the kernel's own measured per-launch 0.887161548 ms within 15%. Gate (ii) requires the untouched matrix class window for both arms and their ratio; a ratio change above 3% is CONTAMINATED_FOR_CLASS_PRICING. Gate (iii) requires stream 3cb65cad26f0a517 and logits db90f032... pins to remain exact. Gate (iv) requires layout stamps of 16,384 B, blocks_per_CU=4, 31 launches per rep, and the instrument's own cost printed per phase.

FIXED READS: a phase holding at least 60% of the kernel wall makes that phase the campaign target, priced against the 18.057157 ms class ceiling. No phase reaching 40% means the cost is spread across the loop; the kernel form is the target and R22's inner-loop re-argue becomes the route, stated in the same breath. If gate (i) fails, publish an instrument finding, no partition, and no third attempt without a named defect site.

TERMINAL: no speed sentence and no anchor percentage; Cloudy computes them.
