CC = gcc
LIB_ROOT ?= ../lib
NATIVE_FLAGS ?= -march=native
CPPFLAGS += -Iinclude -I$(LIB_ROOT)/unit/include
CFLAGS += -std=c11 -O2 -Wall -Wextra -Werror -pedantic $(NATIVE_FLAGS)

FF_GRID := 1_0 2_0 3_0 4_0 1_1 2_1 3_1 4_1 1_2 2_2 3_2 4_2 \
	1_4 2_4 3_4 4_4 6_4 8_4 12_4 16_4
FF_OBJ := $(addprefix $(CACHE)/ff_,$(addsuffix .o,$(FF_GRID)))
FMA_OBJ := $(addprefix $(CACHE)/,fma_network.o fma_optimizer.o candidates.o)
SPN_OBJ := $(addprefix $(CACHE)/,spn_network.o spn_optimizer.o spn_structure.o spn_benchmark.o \
	spn_r1.o spn_r1_policy.o)
R2 ?= 1
ifeq ($(R2),1)
CPPFLAGS += -DSPN_R2
SPN_OBJ += $(addprefix $(CACHE)/,spn_simplify.o spn_sensitivity.o spn_r2.o)
endif
OBJ := $(SPN_OBJ) $(FMA_OBJ) $(FF_OBJ) $(addprefix $(CACHE)/,main.o benchmark.o \
	fma_benchmark.o ff_control.o dataset.o hal_linux_x86_64.o)
TEST_OBJ := $(filter-out $(CACHE)/spn_benchmark.o $(CACHE)/spn_r1.o $(CACHE)/spn_r2.o,$(SPN_OBJ)) $(FMA_OBJ) $(CACHE)/hal_linux_x86_64.o $(addprefix $(CACHE)/,test_main.o dataset.o unit.o)
TEST_OUTPUT := $(RELEASE)/spn_test

build: $(RELEASE)/$(TARGET) $(CACHE)/manifest.json

$(RELEASE)/$(TARGET): $(OBJ) | $(RELEASE)
	$(CC) $(LDFLAGS) $(OBJ) $(LDLIBS) -lm -o "$@"

$(TEST_OUTPUT): $(TEST_OBJ) | $(RELEASE)
	$(CC) $(LDFLAGS) $(TEST_OBJ) $(LDLIBS) -lm -o "$@"

$(CACHE)/candidates.c $(CACHE)/manifest.json &: scripts/generate.py | $(CACHE)
	python3 -B "$<" "$(CACHE)/candidates.c" "$(CACHE)/manifest.json"

$(CACHE)/candidates.o: $(CACHE)/candidates.c | $(CACHE)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Wno-missing-field-initializers -fstack-usage -MMD -MP -c "$<" -o "$@"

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
