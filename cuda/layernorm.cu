#include "clipcu/kernels.hpp"

// Stage 4 owns LayerNorm implementation and promotion from dev/cuda after
// reference validation and measurement. Stage 0 keeps only this build boundary.
