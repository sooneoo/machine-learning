PLATFORM ?= linux_x86_64
CACHE := .cache/$(PLATFORM)
RELEASE := $(CACHE)/release
TARGET := dense_xor

.PHONY: all build exec env test clean

all: build

include config/$(PLATFORM).mk
