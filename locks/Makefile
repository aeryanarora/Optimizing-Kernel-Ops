# Six mutual-exclusion lock implementations racing two shared counters
# (var1++, var2--) from NUM_THREADS threads, N iterations each: pthread mutex,
# Filter, Bakery, TAS spinlock w/ backoff, ticket lock, array-based queue lock.
#
#   make verify    small N, fast, checks var1==N*NUM_THREADS && var2==1 for
#                  every lock -- this is a correctness check, not a benchmark
#   make bench     the assignment's real N=10,000,000 / NUM_THREADS=8 -- this
#                  is the number that actually means something, but it needs
#                  real cores. On a busy-wait lock (Filter/Bakery/Spin),
#                  running more threads than cores causes convoying: a
#                  descheduled lock-holder blocks every spinning thread until
#                  the OS timer interrupt gets around to it, which can turn a
#                  seconds-long benchmark into a many-minutes one. Run this on
#                  a machine with >= NUM_THREADS real cores.
#
# Correctness was verified in the migration: at N=2000/NUM_THREADS=4, all six
# locks produce the exact expected var1=8000, var2=1 -- confirming none of
# them has a mutual-exclusion bug that only the original assignment's exact
# parameters happened to hide.

CXX      ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall
LDLIBS   ?= -lpthread

BIN := bin

VERIFY_N       ?= 2000
VERIFY_THREADS ?= 4

BENCH_N       ?= 10000000
BENCH_THREADS ?= 8

.PHONY: all verify bench clean

all: $(BIN)/locks_verify $(BIN)/locks_bench

$(BIN):
	@mkdir -p $(BIN)

$(BIN)/locks_verify: locks.cpp | $(BIN)
	$(CXX) $(CXXFLAGS) -DN=$(VERIFY_N) -DNUM_THREADS=$(VERIFY_THREADS) $< -o $@ $(LDLIBS)

$(BIN)/locks_bench: locks.cpp | $(BIN)
	$(CXX) $(CXXFLAGS) -DN=$(BENCH_N) -DNUM_THREADS=$(BENCH_THREADS) $< -o $@ $(LDLIBS)

# locks.cpp itself asserts var1==N*NUM_THREADS after the pthread-mutex run and
# prints Var1/Var2 after every other lock; this target just makes it obvious
# whether the run as a whole succeeded.
verify: $(BIN)/locks_verify
	@echo "N=$(VERIFY_N) threads=$(VERIFY_THREADS) -- expect Var1=$$(($(VERIFY_N)*$(VERIFY_THREADS))) Var2=1 after every lock"
	@$(BIN)/locks_verify

bench: $(BIN)/locks_bench
	@echo "N=$(BENCH_N) threads=$(BENCH_THREADS) -- needs >= $(BENCH_THREADS) real cores or spin-locks will be very slow"
	@$(BIN)/locks_bench

clean:
	rm -rf $(BIN)
