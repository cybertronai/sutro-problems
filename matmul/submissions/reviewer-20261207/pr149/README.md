# Independent verification — December 7, 2026

The retained reports document the exact polynomial proof for all sixteen output
entries and the unchanged trusted scorer's result of 659 weighted reads. This is
a static model result, not measured physical energy. The optional test-discovery
dependency failure is preserved separately from the completed proof.

`verify_cpu.py` is the frozen audit implementation as run in the review
workspace. It references that workspace's private `run/` snapshot layout, which
is not bundled here; it is not a standalone packaged replay command. Its
original bytes are preserved for inspection. The submission's main report
retains the author's runnable verifier command. Exact source and evidence hashes
are in the reports; `evidence-sha256.json` inventories every file in this
directory except itself.
