CC = gcc
LIB_ROOT ?= ../lib
CFLAGS += -std=c11 -O2 -Wall -Wextra -Werror -pedantic
CPPFLAGS += $(EXTRA_CPPFLAGS) -Iinclude -I$(LIB_ROOT)/alloc/include -I$(LIB_ROOT)/unit/include

MODEL_OBJ := $(addprefix $(CACHE)/,dataset.o ff_network.o ff_optimizer.o \
	b_network.o b_optimizer.o pbn_network.o pbn_optimizer.o)
OBJ := $(MODEL_OBJ) $(CACHE)/main.o $(CACHE)/hal_linux_x86_64.o
TEST_OBJ := $(MODEL_OBJ) $(CACHE)/test_main.o $(CACHE)/unit.o
BIN_OUTPUT := $(RELEASE)/$(TARGET)
TEST_OUTPUT := $(RELEASE)/bezier_nn_test

build: $(BIN_OUTPUT)

$(BIN_OUTPUT): $(OBJ) | $(RELEASE)
	$(CC) $(LDFLAGS) $(OBJ) $(LDLIBS) -lm -o "$@"

$(TEST_OUTPUT): $(TEST_OBJ) | $(RELEASE)
	$(CC) $(LDFLAGS) $(TEST_OBJ) $(LDLIBS) -lm -o "$@"

$(CACHE)/%.o: src/%.c | $(CACHE)
	$(CC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c "$<" -o "$@"

$(CACHE)/test_main.o: tests/main.c | $(CACHE)
	$(CC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c "$<" -o "$@"

$(CACHE)/unit.o: $(LIB_ROOT)/unit/src/unit.c | $(CACHE)
	$(CC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c "$<" -o "$@"

-include $(sort $(OBJ:.o=.d) $(TEST_OBJ:.o=.d))
