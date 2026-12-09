#!/bin/sh
# Builds the solver next to this script.
#   search      GPU build, if nvcc is on the PATH
#   search_cpu  CPU build of the same code, for testing
#   search_armsha_cpu  on 64-bit ARM only: the CPU build with the SHA-256 instructions (sha256_armv8.h)
#   search_shani_cpu   on x86-64 whose CPU has the SHA extensions: the CPU build with them (sha256_x86.h)
#   search_metal       on Apple silicon: the same searches on the GPU through Metal (search.metal, metal_shim.h)
#   lib<name>.so, .dylib on macOS   the kernels Python calls in its own process (qsb2/kernels.py), one for each
#                      <name>_kernel.cpp here; lib<name>_plain is the same without the SHA-256 instructions, for tests;
#                      on x86-64, lib<name>_emulated is the code for the SHA extensions with those instructions in
#                      plain C++ (sha_ni_emulated.h), for tests on a CPU without them
#
# The CPU builds are compiled with -O2 on every architecture. -O3 was measured on x86-64 (docs/opt-cpu.md, "-O2
# against -O3"): what it gained it gained by unrolling loops that the source now unrolls itself, and it lost about a
# tenth of mode 8 with 16 lanes in search_cpu. On 64-bit ARM neither level was measured. No -march: search_cpu runs
# on every x86-64 CPU and picks its width when it starts.
set -e
cd "$(dirname "$0")"
g++ -O2 -std=gnu++17 -x c++ -DQSB_HOST_BUILD -pthread -o search_cpu search.cu
echo "built search_cpu"
case "$(uname -m)" in
    arm64|aarch64)
        g++ -O2 -std=gnu++17 -x c++ -DQSB_HOST_BUILD -DQSB_ARM_SHA -pthread -o search_armsha_cpu search.cu
        echo "built search_armsha_cpu"
        ;;
    x86_64|amd64)
        # Only where this CPU has the instructions: elsewhere the build would stop at its first hash.
        if grep -qw sha_ni /proc/cpuinfo 2>/dev/null || sysctl -n machdep.cpu.leaf7_features 2>/dev/null | grep -qw SHA; then
            g++ -O2 -std=gnu++17 -x c++ -DQSB_HOST_BUILD -DQSB_X86_SHA -msha -msse4.1 -pthread -o search_shani_cpu search.cu
            echo "built search_shani_cpu"
        else
            rm -f search_shani_cpu
            echo "this CPU has no SHA extensions: search_shani_cpu was skipped"
        fi
        ;;
esac
# The kernels in shared libraries. -O3: measured on 64-bit ARM only. On 64-bit ARM Linux the compiler is told of the
# SHA-256 instructions where the CPU has them (Apple's compiler assumes them), on x86-64 of the SHA extensions where
# the CPU has them, as for search_shani_cpu above; without them, and on every other architecture, the kernels are
# plain C++.
lib=so; [ "$(uname -s)" = Darwin ] && lib=dylib
sha=; emulated=
case "$(uname -m)" in
    arm64|aarch64) grep -qw sha2 /proc/cpuinfo 2>/dev/null && sha=-march=armv8-a+crypto ;;
    x86_64|amd64)
        emulated="-DPQSB_SHA_NI_EMULATED -msse4.1"
        if grep -qw sha_ni /proc/cpuinfo 2>/dev/null || sysctl -n machdep.cpu.leaf7_features 2>/dev/null | grep -qw SHA; then
            sha="-msha -msse4.1"
        fi ;;
esac
for kernel in *_kernel.cpp; do
    [ -f "$kernel" ] || continue
    name=${kernel%.cpp}
    g++ -O3 -std=gnu++17 -shared -fPIC -pthread $sha -o "lib$name.$lib" "$kernel"
    g++ -O3 -std=gnu++17 -shared -fPIC -pthread -DPQSB_PLAIN_SHA -o "lib${name}_plain.$lib" "$kernel"
    echo "built lib$name.$lib and lib${name}_plain.$lib"
    if [ -n "$emulated" ]; then
        g++ -O3 -std=gnu++17 -shared -fPIC -pthread $emulated -o "lib${name}_emulated.$lib" "$kernel"
        echo "built lib${name}_emulated.$lib"
    fi
done
if [ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ]; then
    # The kernels, as one source with the headers it includes written in, built into search_metal: compiled when it
    # starts. Where Xcode is installed, xcrun metal and metallib also compile them ahead into search.metallib, which
    # search_metal loads from its own directory in place of the source.
    inline() { awk -v dir="$(dirname "$1")" 'function inc(f,  line) {
            while ((getline line < f) > 0) {
                if (line ~ /^#include "[^"]+"/) { split(line, p, "\""); inc(dir "/" p[2]) } else print line
            }
            close(f)
        } BEGIN { inc(ARGV[1]); exit }' "$1"; }
    { printf 'static const char QSB_METAL_SRC[] = R"QSBMETAL('; inline search.metal; printf ')QSBMETAL";\n'; } > search_metal_src.inc
    rm -f search.metallib
    if xcrun -f metal >/dev/null 2>&1 && xcrun -f metallib >/dev/null 2>&1; then
        xcrun metal -c -I . -o search.air search.metal && xcrun metallib -o search.metallib search.air && rm -f search.air
        echo "built search.metallib"
    else
        echo "xcrun metal not found (no Xcode): search_metal compiles its kernels when it starts"
    fi
    clang++ -O2 -std=gnu++17 -x c++ -c -o search_metal_host.o search_metal.cpp
    clang++ -O2 -std=gnu++17 -fobjc-arc -c -o metal_runtime.o metal_runtime.mm
    clang++ -o search_metal search_metal_host.o metal_runtime.o -framework Metal -framework Foundation
    rm -f search_metal_host.o metal_runtime.o
    echo "built search_metal"
fi
if command -v nvcc >/dev/null 2>&1; then
    nvcc -O3 -o search search.cu
    echo "built search"
else
    echo "nvcc not found: the GPU build was skipped"
fi
