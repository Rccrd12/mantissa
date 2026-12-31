// Holds all but argv[1] GiB of the card until it is stopped, so a big card stands in for a smaller one
// (gpu-pctune.sh, gpu-older-cards.sh).
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
int main(int argc, char** argv) {
  size_t f = 0, t = 0; cudaMemGetInfo(&f, &t);
  const double keep = atof(argv[1]) * 1073741824.0;
  if (t <= keep) { printf("ballast: the card has %.1f GiB, nothing held\n", t / 1073741824.0); fflush(stdout); pause(); }
  size_t want = (size_t) (t - keep); void* p = nullptr;
  while (want > ((size_t) 64 << 20) && cudaMalloc(&p, want) != cudaSuccess) want -= (size_t) 64 << 20;
  printf("ballast: %.2f GiB held of %.1f GiB\n", want / 1073741824.0, t / 1073741824.0); fflush(stdout);
  pause();
}
