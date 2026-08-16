# Project status

## Active stage

**Stage 1 — Authoritative PyTorch reference + model inventory**

State: **ACTIVE**  
Human approval: **PENDING**

## Rule

Codex may work only on the active stage. It must produce a review packet and stop. Only the human owner may approve advancement.

## Current Stage 1 acceptance criteria

- [x] OpenAI CLIP ViT-B/32 loads through the authoritative Python reference
- [x] Named parameters, dtypes, and exact shapes are inventoried from the loaded model
- [x] Deterministic image and text inputs are generated with documented provenance
- [x] Required image, text, attention, MLP, normalized-feature, and logits activations are captured
- [x] Fixture manifest records names, shapes, dtypes, semantics, and FP32 tolerances
- [x] `docs/MODEL_SPEC.md` reflects observed ViT-B/32 behavior
- [x] Python reference and fixture tests pass
- [x] Reviewer agent reports no blocking Stage 1 issues
- [x] Bug Hunter reports no blocking Stage 1 issues
- [ ] Human explicitly approves Stage 1 and advancement to Stage 2

## History

| Stage | Result | Human approval |
|---|---|---|
| 0 | Review packet accepted | Approved 2026-08-15 |
| 1 | Review packet ready | Pending |
