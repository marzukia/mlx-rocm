# RULING 4280 localization read

STATUS=FILE_ONLY_READ; CARD=ZERO; BUILD=ZERO; DECODE=FROZEN.

BLOCKING_CALL=hipblaslt_ext::Gemm::initialize, before Gemm::run returns.
EVIDENCE=K=3072 prints enter then extension status=0 in the same process. K=8192 prints gemm-enter, before-heuristic, enter, then timeout without extension completion. The detached watchdog status=-1 line proves a synchronous extension call had not returned; the later status=0 event timeouts are GPU-completion waits.
CAVEAT=the prints do not separately timestamp the Gemm and GemmTuning constructors. The initialize localization is the strongest code-supported reading, not a frame-level proof.

ORDERING=NOT_THE_DEFECT_ON_API_EVIDENCE.
The installed hipblaslt-ext.hpp documents that the Gemm constructor sets the problem, GemmTuning supplies independent tuning parameters, initialize creates kernel arguments, and run executes those arguments. The committed order is construction, workspace setup, tuning, initialize, run, matching that contract. K=8192 and K=3072 differ in shape/API completion, not in call ordering.

ORDERING_CHANGE=NONE_JUSTIFIED.
PREDICTION=moving GemmTuning construction before Gemm construction will retain the K=8192 gemm-enter-to-timeout signature within a single 30 s probe; K=3072 will retain enter-to-extension status=0. An enter-to-extension K=8192 result would falsify this read and justify one bounded ordering probe.

DISPOSITION=API_UNSUPPORTED_FOR_K8192_SHAPE_FAMILY; SELECTOR_FAMILY_CLOSES_WITH_NO_FURTHER_CARD_UNLESS_THE_PREDICTION_IS_FALSIFIED.

STOP_BREACH=193.203 s spent against the 150 s cap; overage=43.203 s. Control=stop after one reproduction unless a named control is missing.
MANIFEST_DEFECT=the build/ ignore rule excluded three build env files from the commit. They are force-added, and the manifest is regenerated from git ls-files after the commit; md5sum -c must return rc=0.
