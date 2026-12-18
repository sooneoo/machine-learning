PLATFORM ?= linux_x86_64
CACHE := .cache/$(PLATFORM)
RELEASE := $(CACHE)/release
TARGET := spn
DATA ?= .cache/data/iris.data

.PHONY: all build exec env clean test
all: build

include config/$(PLATFORM).mk

exec: build
	FMA_CC="$(CC)" FMA_CFLAGS="$(CFLAGS)" python3 -B scripts/run.py \
		"$(RELEASE)/$(TARGET)" "$(DATA)" "$(CACHE)/manifest.json" "$(CACHE)/results"
	python3 -B scripts/analyze.py "$(CACHE)/results"
	python3 -B scripts/verify-results.py "$(RELEASE)/$(TARGET)" "$(DATA)" "$(CACHE)/results"
	python3 -B scripts/archive.py "$(CACHE)/results"

test: $(TEST_OUTPUT)
	$(TEST_OUTPUT)

env: $(CACHE) $(RELEASE)

$(CACHE):
	mkdir -p "$@"

$(RELEASE): | $(CACHE)
	mkdir -p "$@"

clean:
	rm -rf "$(CACHE)"
