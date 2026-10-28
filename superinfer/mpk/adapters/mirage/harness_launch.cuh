// Harness-only launch checks: fail before another launch can erase the first error.
// The location is where the error was observed; a prior asynchronous fault may also surface here.
#pragma once
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

inline void si_check_launch(cudaError_t error, char const *file, int line) {
  if (error != cudaSuccess) {
    std::fprintf(stderr, "HARNESS-LAUNCH: FAIL %s:%d: %s\n", file, line, cudaGetErrorString(error));
    std::fflush(stderr);
    std::exit(EXIT_FAILURE);
  }
}

// Variadic for template and launch-config commas. No synchronization: async errors remain the caller's check.
// Exit rather than return: launches also occur inside void timing lambdas, whose caller could ignore a return.
#define SI_CUDA_LAUNCH(...)                                      \
  do {                                                           \
    __VA_ARGS__;                                                 \
    si_check_launch(cudaGetLastError(), __FILE__, __LINE__);       \
  } while (0)
