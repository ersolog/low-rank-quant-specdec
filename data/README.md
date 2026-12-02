# Data

`wikitext2_train.txt` and `wikitext2_test.txt` are the raw WikiText-2 (v1) train and test splits, as plain text.
WikiText was released by Merity et al., *Pointer Sentinel Mixture Models* (2016), under the
[Creative Commons Attribution-ShareAlike licence](https://creativecommons.org/licenses/by-sa/3.0/); these copies are
redistributed under the same licence. The experiments read fixed windows of 1,024 tokens from the start of each file
(`scripts/tf_baseline.py: windows`), so shipping the exact files keeps the results reproducible.

MD5: train `7638a31ecb8d3c69f24f7ae7321727a1`, test `3ce70e934626c0be8527be55dec34963`.
