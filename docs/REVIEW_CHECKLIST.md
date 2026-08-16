# Stage review checklist

Use this before asking for human approval.

## Scope
- [ ] Work matches only the active stage
- [ ] No unrequested future-stage implementation
- [ ] Docs do not claim future features are complete

## Correctness
- [ ] Tests added/updated
- [ ] Reference comparison performed where applicable
- [ ] Numerical tolerances documented
- [ ] Error paths checked
- [ ] CUDA errors checked where applicable

## Performance
- [ ] No invented benchmark claims
- [ ] Benchmark methodology documented
- [ ] Optimization has measured before/after evidence, if applicable

## Code quality
- [ ] Build warnings reviewed
- [ ] Ownership/lifetimes clear
- [ ] Layout/shape assumptions commented
- [ ] No unnecessary abstraction/dependency

## Independent review
- [ ] Reviewer Agent report completed
- [ ] Bug Hunter report completed
- [ ] Blocking issues resolved or clearly escalated

## Output
- [ ] Review packet includes commands and outcomes
- [ ] Known limitations listed
- [ ] Human approval explicitly requested
- [ ] Agent stops after review packet
