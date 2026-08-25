# CPU benchmarks: stages 1-4 (baseline, cpu-opt, simd, openmp).
# CUDA (stage 5) lives in Makefile.cuda -- kept separate so this file builds and
# runs on any machine, with or without a GPU or nvcc installed.
#
#   make               build every CPU benchmark
#   make bench         build + run the full size sweep, append results to CSV
#   make bench-gemm    run one op
#   make clean
#
# Knobs:
#   THREADS=8          OpenMP thread count for the stage-4 numbers
#   BENCH_REPS=7       timed repetitions per variant (median is reported)
#   CSV=path.csv       where to append machine-readable results
#   SIZES="512 1024"   override an op's default size sweep

CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -march=native -mavx2 -mfma -fopenmp -Wall
LDLIBS   ?= -lpthread

BIN      := bin
CSV      ?= $(CURDIR)/../results/cpu_results.csv
THREADS  ?= $(shell nproc)
BENCH_REPS ?= 5

# Each op: <target name> : <source path>
OPS := \
  stencil2d:stencil/2d/stencil2d_cpu.cpp \
  stencil3d:stencil/3d/stencil3d_cpu.cpp \
  conv2d:convolution/2d/conv2d_cpu.cpp \
  conv3d:convolution/3d/conv3d_cpu.cpp \
  scan:scan/scan_cpu.cpp \
  gemm:gemm/gemm_cpu.cpp \
  transpose:transpose/transpose_cpu.cpp \
  attention:attention/attention_cpu.cpp

OP_NAMES := $(foreach o,$(OPS),$(word 1,$(subst :, ,$(o))))
BINS     := $(addprefix $(BIN)/bench_,$(OP_NAMES))

.PHONY: all bench clean list $(addprefix bench-,$(OP_NAMES))

all: $(BINS)

list:
	@echo "ops: $(OP_NAMES)"

$(BIN):
	@mkdir -p $(BIN)

# Generate one build rule per op from the OPS table.
define OP_RULE
$(BIN)/bench_$(1): $(2) ../common/bench.h | $(BIN)
	$$(CXX) $$(CXXFLAGS) $(2) -o $$@ $$(LDLIBS)

bench-$(1): $(BIN)/bench_$(1)
	@mkdir -p $$(dir $$(CSV))
	@OMP_NUM_THREADS=$$(THREADS) OMP_PROC_BIND=close OMP_PLACES=cores \
	 BENCH_REPS=$$(BENCH_REPS) BENCH_CSV=$$(CSV) $$< $$(SIZES)
endef

$(foreach o,$(OPS),$(eval $(call OP_RULE,$(word 1,$(subst :, ,$(o))),$(word 2,$(subst :, ,$(o))))))

# Full sweep. Runs every op in sequence and appends to one CSV.
bench: all
	@mkdir -p $(dir $(CSV))
	@echo "host: $$(uname -sm) | threads: $(THREADS) | reps: $(BENCH_REPS)"
	@echo "cpu:  $$(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | xargs)"
	@echo "csv:  $(CSV)"
	@for op in $(OP_NAMES); do \
	  echo ""; echo "##### $$op #####"; \
	  OMP_NUM_THREADS=$(THREADS) OMP_PROC_BIND=close OMP_PLACES=cores \
	  BENCH_REPS=$(BENCH_REPS) BENCH_CSV=$(CSV) $(BIN)/bench_$$op $(SIZES) || exit 1; \
	done
	@echo ""; echo "wrote $(CSV)"

clean:
	rm -rf $(BIN)
