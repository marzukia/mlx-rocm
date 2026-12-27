# hipBLASLt extension contract bank

SOURCE_PATH=/usr/include/hipblaslt/hipblaslt-ext.hpp
SOURCE_SHA256=8299f3f53ddadde571c15a3b8289d78d22b2c64c41f4cc47d81054242f7d3eea
ROCM_VERSION=7.2.0
HIPBLASLT_HEADER_VERSION=1.4.1
HIPBLASLT_PACKAGE_VERSION=10.0+dfsg-0ubuntu1
EXCERPT_WHITESPACE=normalized only; line numbers refer to the source file.

- Line 268, GemmTuning::setSplitK: Set the value of splitK, 0 is off (use the splitK inside the solution).
- Lines 493 and 527, GemmInstance::initialize: This function creates kernel arguments from a given hipblaslt_ext::GemmInstance, then saves the arguments inside the instance.
- Line 562, GemmInstance::run: Execute the kernel arguments stored inside hipblaslt_ext::GemmInstance.
- Lines 617 and 642, Gemm constructors: This constructor sets up the problem from hipBLASLt structures. For more information about the structures, see hipblasLtMatmul.

CONTRACT_READ=The Gemm constructor establishes the problem. GemmTuning supplies independent tuning parameters. initialize creates and stores kernel arguments. run executes those stored arguments. The committed order therefore matches the documented API contract; the K=8192 closure rests on absence of completion, not on a claim about constructor timestamps.
