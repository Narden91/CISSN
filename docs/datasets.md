# Dataset protocol

`ETTh1` supplies development diagnostics; `ETTh2`, `weather`, and `exchange_rate` are exposed datasets. `ECL` and `solar` supplied the prespecified tests. Their paths, dimensions, frequencies, horizons, available integrity fingerprints, and structural checks live in `cissn/data/registry.py`. See [the ECL prespecification](prespecification.md) and [the Solar prespecification](prespecification_solar.md) for the analysis and claim-reading rules.

Each run verifies the configured dataset file before loading. Cached verification is specific to the file, dataset identity, and checksum requirement, and expires when the file size or modification time changes. The saved `protocol.json` records that file's observed SHA-256, registered fingerprint when available, configuration, source revision, environment, and deterministic protocol hash. A missing file or a failed registered integrity check stops the run.

Splits remain chronological. The configured `cal_fraction` carves a calibration tail from the canonical training window; validation remains separate for early stopping and test data is not used for training, calibration, or tuning.
