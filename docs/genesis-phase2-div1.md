# Genesis Phase II Division I (BioLLM)

Dataset/checkpoint/model registry (`src/registry.py`, stdlib only) wired
into `src/train.py` (`--registry-check` offline gate, `--registry`
fail-closed gate + checkpoint registration) and `data/build_corpus.py`
(dataset registry entry beside the split manifest). License obligations
recorded (CC BY-SA attribution+share-alike; NC and OpenStax without
written permission blocked). Yamanaka gate: v0.2.3 frozen, extraction
unverified, no training/extraction/clinical use. Sinclair context 128
tokens. Offline synthetic tests: `tests/test_registry.py`.
