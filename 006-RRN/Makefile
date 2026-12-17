PLATFORM ?= linux_x86_64
CACHE := .cache/$(PLATFORM)
RELEASE := $(CACHE)/release
TARGET := rrn
DATA ?= .cache/data/iris.data

.PHONY: all build exec env clean test
all: build

include config/$(PLATFORM).mk

exec: build
	RRN_CC="$(CC)" RRN_CFLAGS="$(CFLAGS)" \
		python3 scripts/run.py "$(RELEASE)/$(TARGET)" "$(DATA)" "$(CACHE)/results"

test: $(TEST_OUTPUT)
	$(TEST_OUTPUT)

env: $(CACHE) $(RELEASE)

$(CACHE):
	mkdir -p "$@"

$(RELEASE): | $(CACHE)
	mkdir -p "$@"

clean:
	rm -rf "$(CACHE)"
