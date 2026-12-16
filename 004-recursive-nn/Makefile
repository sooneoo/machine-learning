PLATFORM ?= linux_x86_64
CACHE := .cache/$(PLATFORM)
RELEASE := $(CACHE)/release
TARGET := recursive_nn

.PHONY: all build exec env clean test forward recursive
all: build

include config/$(PLATFORM).mk

exec: build
	$(BIN_OUTPUT) --forward --trace "$(CACHE)/forward-trace.csv" $(ARGS)
	$(BIN_OUTPUT) --recursive --trace "$(CACHE)/recursive-trace.csv" $(ARGS)

forward: build
	$(BIN_OUTPUT) --forward --trace "$(CACHE)/forward-trace.csv" $(ARGS)

recursive: build
	$(BIN_OUTPUT) --recursive --trace "$(CACHE)/recursive-trace.csv" $(ARGS)

test: $(TEST_OUTPUT)
	$(TEST_OUTPUT)

env: $(CACHE) $(RELEASE)

$(CACHE):
	mkdir -p "$@"

$(RELEASE): | $(CACHE)
	mkdir -p "$@"

clean:
	rm -rf "$(CACHE)"
