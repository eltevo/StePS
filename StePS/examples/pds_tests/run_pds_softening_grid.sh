#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
nvcc="${CUDA_PATH:-/usr/local/cuda}/bin/nvcc"
tmp=$(mktemp -d)
trap 'rm -f "$tmp/test" "$tmp/cpu.o" "$tmp/cuda.o" "$tmp/compare.o"; rmdir "$tmp"' EXIT HUP INT TERM
mpi_inc=$(mpicxx --showme:compile)
mpi_libs=$(mpicxx --showme:link)

for softening in spline c2; do
    for precision in double single; do
        flags="-DPOINCARE_DODECAHEDRAL -DUSE_BH=0.3 -DUSE_CUDA"
        if [ "$softening" = c2 ]; then flags="$flags -DGRAVITYSOFTENINGC2"; fi
        if [ "$precision" = single ]; then flags="$flags -DUSE_SINGLE_PRECISION"; fi
        echo "Testing PDS $softening softening: $precision"
        # shellcheck disable=SC2086
        "$nvcc" -O2 -std=c++17 ${CUDA_ARCH_FLAGS:-} \
            -Xcompiler=-fopenmp,-ffunction-sections,-fdata-sections -Xlinker --gc-sections \
            $mpi_inc $flags "$root/examples/pds_tests/pds_softening_grid.cu" $mpi_libs -o "$tmp/test"
        "$tmp/test"
    done

    for method in direct bh; do
        flags="-DPOINCARE_DODECAHEDRAL"
        if [ "$softening" = c2 ]; then flags="$flags -DGRAVITYSOFTENINGC2"; fi
        if [ "$method" = bh ]; then flags="$flags -DUSE_BH=0.000001"; fi
        echo "Comparing PDS CPU/GPU: $softening $method"
        # shellcheck disable=SC2086
        mpicxx -O2 -std=c++17 -fopenmp -ffunction-sections -fdata-sections -I"$root/src" \
            $flags -Dforces_pds=cpu_forces_pds -Drecalculate_softening=cpu_recalculate_softening \
            -c "$root/src/forces.cc" -o "$tmp/cpu.o"
        # shellcheck disable=SC2086
        mpicxx -O2 -std=c++17 -fopenmp -ffunction-sections -fdata-sections -I"$root/src" \
            $flags -c "$root/examples/pds_tests/pds_force_compare.cc" -o "$tmp/compare.o"
        # shellcheck disable=SC2086
        "$nvcc" -O2 -std=c++17 ${CUDA_ARCH_FLAGS:-} -Xcompiler=-fopenmp,-ffunction-sections,-fdata-sections \
            $mpi_inc $flags -DUSE_CUDA -c "$root/src/forces_cuda.cu" -o "$tmp/cuda.o"
        # shellcheck disable=SC2086
        "$nvcc" -Xcompiler=-fopenmp -Xlinker --gc-sections \
            "$tmp/compare.o" "$tmp/cpu.o" "$tmp/cuda.o" $mpi_libs -o "$tmp/test"
        OMP_NUM_THREADS=1 "$tmp/test"
    done
done
