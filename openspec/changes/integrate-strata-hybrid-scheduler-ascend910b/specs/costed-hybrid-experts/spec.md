## ADDED Requirements
### Requirement: Exactly-once routed execution
The scheduler SHALL preserve every Top-K contribution across concurrent CPU and NPU execution, paging, slot replacement and failure.
#### Scenario: Overlapping work or partial failure
- **WHEN** route results arrive out of order or an expert transfer fails
- **THEN** reject incomplete generations and use the validated fallback or fail explicitly before committing output.
### Requirement: Held-out performance evidence
The service SHALL select policy on a disjoint tuning set and compare frozen candidates against same-mode full-resident W8 B0.
#### Scenario: Best policy saves memory but is slower
- **WHEN** equal-KV HBM improves but equal-HBM throughput misses G3
- **THEN** report capacity separately and do not claim an inference speedup.
