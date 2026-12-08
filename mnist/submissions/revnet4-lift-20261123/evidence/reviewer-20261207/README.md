# Independent evidence review — December 7, 2026

The JSON reports retain the independent reconstruction of the eleven supplied
prediction files, trusted dataset/evaluator inputs, source provenance and saved
NVML counters. They describe evidence reconstruction, not an additional training
batch.

`reconstruct_author.py` and `reconstruct_energy_provenance.py` are the frozen audit
implementations as run in the review workspace. They reference its private
`head/` and `base/` snapshot layout, which is not bundled here; they are not
standalone packaged replay commands. Their original bytes are preserved for
inspection. The submission's main README retains the author's reproduction
commands. Exact reviewed source, input and evidence hashes are in the reports;
`evidence-sha256.json` inventories every file in this directory except itself.
