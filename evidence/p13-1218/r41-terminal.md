# R41 combined terminal

The chain stopped at the corrected N=420 output gate. The token stream matched the banked cold-420 reference, but the logits checksum changed from 6a82896d6cea7d43ffa8e185df1cb210e8cee1d27aac5d42372c8d60e9750929 to 47b6b54dc97deff642cdeaf8fe674af5cc966e10b92bda88345ec82cf4f87571. No speed sentence and no multi-length board are claimed.

The old routed N=420 attempt r41a1 passed its output gate but failed the speed band: median all-rep wall 359.2273185 ms, above the 180 ms fail band. The old N=978 control and the ordered pre-31474ba control passed their output gates. The ordered pre-31474ba control median was 245.8243705 ms; the corrected 31b6741 N=978 control median was 245.9764235 ms, within Cloudy's plus-minus-3-percent in-family band. Both controls had matching streams/logits and hits=125 with inserts=0 in measured reps.

The corrected N=420 attempt r41b-routed-420 stopped after one measured rep with runner rc=3 and OUTPUT_GATE. Its raw files are preserved as an incomplete attempt. Detailed per-rep terminals and manifests are in the five attempt directories; build and code-read records are alongside them.
