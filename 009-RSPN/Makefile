PLATFORM ?= linux_x86_64
CACHE := .cache/$(PLATFORM)
RELEASE := $(CACHE)/release
TARGET := spn
DATA ?= .cache/data/iris.data

.PHONY: all build exec env clean test
all: build

include config/$(PLATFORM).mk

REFERENCE ?= ../008-SPN/.cache/linux_x86_64/r2/release/spn

exec: build
	python3 -B scripts/run-rspn.py "$(RELEASE)/$(TARGET)" "$(REFERENCE)" "$(DATA)" "$(CACHE)/manifest.json" "$(CACHE)/results"
	python3 -B scripts/report-rspn.py "$(CACHE)/results" "$(RELEASE)/$(TARGET)" "$(DATA)"

test: $(TEST_OUTPUT)
	$(TEST_OUTPUT)

env: $(CACHE) $(RELEASE)

$(CACHE):
	mkdir -p "$@"

$(RELEASE): | $(CACHE)
	mkdir -p "$@"

clean:
	rm -rf "$(CACHE)"
