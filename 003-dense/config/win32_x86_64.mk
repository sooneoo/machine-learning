CC = gcc
LIB_ROOT ?= ../lib
CFLAGS += -std=c11 -O2 -Wall -Wextra -Werror -pedantic
CPPFLAGS += -Iinclude -I$(LIB_ROOT)/alloc/include -I$(LIB_ROOT)/unit/include
MKDIR_CMD = cmd /C mkdir
CLEAN_CMD = cmd /C if exist $(CACHE_WIN) rmdir /S /Q $(CACHE_WIN)
DIR_PATH = $(subst /,\,$@)
CACHE_WIN = $(subst /,\,$(CACHE))

MODEL_OBJ := $(CACHE)/dense_model.o $(CACHE)/optimizer.o
DEPTH_OBJ := $(CACHE)/depth_main.o $(CACHE)/depth_trial.o $(CACHE)/adam.o
DEPTH_OBJ += $(CACHE)/dense_model.o
OBJ := $(CACHE)/main.o $(MODEL_OBJ)
TEST_OBJ := $(CACHE)/test_main.o $(CACHE)/unit.o $(MODEL_OBJ)
TEST_OBJ += $(CACHE)/depth_trial.o $(CACHE)/adam.o
BIN_OUTPUT := $(RELEASE)/$(TARGET).exe
TEST_OUTPUT := $(RELEASE)/dense_test.exe
DEPTH_OUTPUT := $(RELEASE)/dense_depth.exe

build: $(BIN_OUTPUT)

$(BIN_OUTPUT): $(OBJ) | env
	$(CC) $(LDFLAGS) $(OBJ) $(LDLIBS) -o $@

$(TEST_OUTPUT): $(TEST_OBJ) | env
	$(CC) $(LDFLAGS) $(TEST_OBJ) $(LDLIBS) -lm -o $@

$(DEPTH_OUTPUT): $(DEPTH_OBJ) | env
	$(CC) $(LDFLAGS) $(DEPTH_OBJ) $(LDLIBS) -lm -o $@

$(CACHE)/%.o: src/%.c | env
	$(CC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

$(CACHE)/test_main.o: tests/main.c | env
	$(CC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

$(CACHE)/unit.o: $(LIB_ROOT)/unit/src/unit.c | env
	$(CC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

-include $(sort $(OBJ:.o=.d) $(TEST_OBJ:.o=.d) $(DEPTH_OBJ:.o=.d))
