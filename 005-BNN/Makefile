PLATFORM ?= linux_x86_64
CACHE := .cache/$(PLATFORM)
RELEASE := $(CACHE)/release
TARGET := bezier_nn

.PHONY: all build exec env clean test
all: build

include config/$(PLATFORM).mk

exec: build
	$(BIN_OUTPUT) --forward --trace "$(CACHE)/forward-trace.csv" $(ARGS)
	$(BIN_OUTPUT) --bezier --trace "$(CACHE)/bezier-trace.csv" $(ARGS)
	$(BIN_OUTPUT) --pbn --trace "$(CACHE)/pbn-trace.csv" $(ARGS)

test: $(TEST_OUTPUT)
	$(TEST_OUTPUT)

env: $(CACHE) $(RELEASE)

$(CACHE):
	mkdir -p "$@"

$(RELEASE): | $(CACHE)
	mkdir -p "$@"

clean:
	rm -rf "$(CACHE)"
