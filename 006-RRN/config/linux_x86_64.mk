CC = gcc
LIB_ROOT ?= ../lib
CPPFLAGS += -Iinclude -I$(LIB_ROOT)/unit/include
CFLAGS += -std=c11 -O2 -Wall -Wextra -Werror -pedantic

FF_GRID := 1_0 2_0 3_0 4_0 1_1 2_1 3_1 4_1 1_2 2_2 3_2 4_2 \
	1_4 2_4 3_4 4_4 6_4 8_4 12_4 16_4
FF_OBJ := $(addprefix $(CACHE)/ff_,$(addsuffix .o,$(FF_GRID)))
RRN_OBJ := $(CACHE)/rrn_network.o $(CACHE)/rrn_optimizer.o $(CACHE)/budget.o
OBJ := $(RRN_OBJ) $(FF_OBJ) $(addprefix $(CACHE)/,main.o benchmark.o \
	rrn_benchmark.o budget_benchmark.o dataset.o hal_linux_x86_64.o)
TEST_OBJ := $(RRN_OBJ) $(CACHE)/test_main.o $(CACHE)/unit.o
TEST_OUTPUT := $(RELEASE)/rrn_test

build: $(RELEASE)/$(TARGET)

$(RELEASE)/$(TARGET): $(OBJ) | $(RELEASE)
	$(CC) $(LDFLAGS) $(OBJ) $(LDLIBS) -lm -o "$@"

$(TEST_OUTPUT): $(TEST_OBJ) | $(RELEASE)
	$(CC) $(LDFLAGS) $(TEST_OBJ) $(LDLIBS) -lm -o "$@"

$(FF_OBJ): $(CACHE)/ff_%.o: src/ff_variant.c | $(CACHE)
	$(CC) $(CPPFLAGS) $(CFLAGS) -DNN_WIDTH=$(word 1,$(subst _, ,$*)) \
		-DNN_DEPTH=$(word 2,$(subst _, ,$*)) -MMD -MP -c "$<" -o "$@"

$(CACHE)/%.o: src/%.c | $(CACHE)
	$(CC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c "$<" -o "$@"

$(CACHE)/test_main.o: tests/main.c | $(CACHE)
	$(CC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c "$<" -o "$@"

$(CACHE)/unit.o: $(LIB_ROOT)/unit/src/unit.c | $(CACHE)
	$(CC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c "$<" -o "$@"

-include $(sort $(OBJ:.o=.d) $(TEST_OBJ:.o=.d))
