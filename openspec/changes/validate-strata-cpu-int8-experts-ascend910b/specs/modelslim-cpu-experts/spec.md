## ADDED Requirements
### Requirement: CPU cold arithmetic
The executor SHALL use original ModelSlim W8 values and match the native activation scales, rounding, SwiGLU and routed output within the existing G0/G1 gates.
#### Scenario: Repeated and extreme input rows
- **WHEN** a token selects multiple cold experts or signed operands reach their limits
- **THEN** quantize the input once per token and reproduce scalar integer accumulators for every projection without intermediate saturation.
### Requirement: Bounded host storage
The K service SHALL reject unsupported layouts/offset semantics or host allocations beyond the 48 GiB container budget.
#### Scenario: Fast kernel unavailable
- **WHEN** an ISA or packed layout is unavailable
- **THEN** report effective dispatch, memory and fallback; never label a floating-point fallback INT8.
