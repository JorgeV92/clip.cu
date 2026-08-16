# Checkpoint / weight format

The planned format is intentionally simple, versioned, and independent of
Python serialization. Its exact v1 schema remains a Stage 2 decision.

## Design requirements

- fixed magic bytes;
- explicit version;
- endianness documented (little-endian for v1);
- model config stored in header;
- tensor count;
- each tensor has a stable id/name, dtype, rank, dimensions, byte length, and aligned payload;
- parser performs overflow/bounds validation;
- malformed files fail loudly.

## Proposed v1 layout

```text
Header
  magic[8]      = "CLIPCU\0\0"
  version       = 1
  header_bytes
  model_kind
  tensor_count
  config fields...

Repeated TensorRecord
  name_length
  dtype
  rank
  dims[rank]
  payload_bytes
  name bytes
  alignment padding
  payload
  alignment padding
```

This is a proposal only until Stage 2. The exporter and C++ parser must share a small explicit spec and tests.

## Dtypes

Initial:
- F32
- I32/I64 only where required for metadata/test input

Later:
- F16

Do not add unsupported dtype tags preemptively.
