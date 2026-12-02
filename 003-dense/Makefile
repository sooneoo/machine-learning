PLATFORM ?= linux_x86_64
CACHE := .cache/$(PLATFORM)
RELEASE := $(CACHE)/release
TARGET := dense_xor
MKDIR_CMD ?= mkdir -p
CLEAN_CMD ?= rm -rf "$(CACHE)"
DIR_PATH = $@

ifeq ($(strip $(CACHE)),)
$(error CACHE must name a build directory)
endif

.PHONY: all build exec env test clean compare-depth compare-adam

all: build

include config/$(PLATFORM).mk

test: $(TEST_OUTPUT)
	$(TEST_OUTPUT)

exec: build
	$(BIN_OUTPUT)

compare-depth: $(DEPTH_OUTPUT)
	$(DEPTH_OUTPUT)

compare-adam: $(DEPTH_OUTPUT)
	$(DEPTH_OUTPUT) --adam

env: $(CACHE) $(RELEASE)

$(CACHE):
	$(MKDIR_CMD) $(DIR_PATH)

$(RELEASE): | $(CACHE)
	$(MKDIR_CMD) $(DIR_PATH)

clean:
	$(CLEAN_CMD)
