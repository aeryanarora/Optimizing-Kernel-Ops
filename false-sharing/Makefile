# False-sharing demo: N threads each own one Padded64 counter (line-padded to
# 64 bytes each specifically to AVOID false sharing) inside tracker.word_count,
# but also contend on two separate global mutexes (line_count_mutex and
# tracker.word_count_mutex) for the two running totals. The perf c2c and
# `perf stat` reports in results/ are from the original assignment's A/B
# comparison of the padded counter array against an unpadded one.
#
#   make verify         run against the small dataset (test1, 5 tiny files) --
#                        fast, exact expected totals are known and checked
#   make run-test1       same dataset, no correctness check, just output
#   make run-test2       the larger dataset (622k lines across 5 files) --
#                        this is the one that actually generates memory
#                        traffic worth profiling with `perf c2c` / `perf stat`
#
# NOTE ON A DATA BUG FOUND DURING MIGRATION: data/prob2-test2/input originally
# contained hardcoded absolute paths from the original machine
# (/Users/.../prob2-test2/file1big.txt etc). The program resolves each line in
# its input file relative to that input file's own directory
# (fill_producer_buffer: p.parent_path() / line), so absolute paths in that
# file silently override the intended relative resolution and every open()
# fails on any machine but the original one. Fixed by rewriting
# data/prob2-test2/input to plain relative filenames, matching test1's
# convention. Verified working after the fix (622009 total lines, matching a
# plain `wc -l` sum of the five input files).

CXX      ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall
LDLIBS   ?= -lpthread

BIN     := bin
THREADS ?= 5

.PHONY: all verify run-test1 run-test2 clean

all: $(BIN)/wordcount

$(BIN):
	@mkdir -p $(BIN)

$(BIN)/wordcount: wordcount.cpp | $(BIN)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDLIBS)

# Independently cross-checked against a plain Python word/line count on the
# same files: expect exactly 19 lines / 202 words for test1's 5 tiny files.
verify: $(BIN)/wordcount
	@out=$$($(BIN)/wordcount 5 data/prob2-test1/input); \
	echo "$$out"; \
	lines=$$(echo "$$out" | grep "Total lines" | grep -o '[0-9]*'); \
	words=$$(echo "$$out" | grep "Total words" | grep -o '[0-9]*'); \
	if [ "$$lines" = "19" ] && [ "$$words" = "202" ]; then \
	  echo "verify: PASSED (19 lines, 202 words, matches independent count)"; \
	else \
	  echo "verify: FAILED (expected 19 lines / 202 words, got $$lines / $$words)"; exit 1; \
	fi

run-test1: $(BIN)/wordcount
	$(BIN)/wordcount $(THREADS) data/prob2-test1/input

run-test2: $(BIN)/wordcount
	$(BIN)/wordcount $(THREADS) data/prob2-test2/input

clean:
	rm -rf $(BIN)
