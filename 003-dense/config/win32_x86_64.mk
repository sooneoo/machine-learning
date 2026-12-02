CC = gcc
LIB_ROOT ?= ../lib
CFLAGS += -std=c11 -O2 -Wall -Wextra -Werror -pedantic
CPPFLAGS += -Iinclude -I$(LIB_ROOT)/alloc/include -I$(LIB_ROOT)/unit/include

MODEL_OBJ := $(CACHE)/dense_model.o $(CACHE)/optimizer.o
OBJ := $(CACHE)/main.o $(MODEL_OBJ)
TEST_OBJ := $(CACHE)/test_main.o $(CACHE)/unit.o $(MODEL_OBJ)
BIN_OUTPUT := $(RELEASE)/$(TARGET).exe
TEST_OUTPUT := $(RELEASE)/dense_test.exe

build: $(BIN_OUTPUT)

exec: build
	$(BIN_OUTPUT)

test: $(TEST_OUTPUT)
	$(TEST_OUTPUT)

env: $(RELEASE)

$(RELEASE):
	powershell.exe -NoProfile -NonInteractive -Command "[void][IO.Directory]::CreateDirectory('$@')"

clean:
	powershell.exe -NoProfile -NonInteractive -Command "if (Test-Path -LiteralPath '$(CACHE)') { Remove-Item -LiteralPath '$(CACHE)' -Recurse -Force }"

$(BIN_OUTPUT): $(OBJ) | env
	$(CC) $(LDFLAGS) $(OBJ) $(LDLIBS) -o $@

$(TEST_OUTPUT): $(TEST_OBJ) | env
	$(CC) $(LDFLAGS) $(TEST_OBJ) $(LDLIBS) -o $@

$(CACHE)/%.o: src/%.c | env
	$(CC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

$(CACHE)/test_main.o: tests/main.c | env
	$(CC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

$(CACHE)/unit.o: $(LIB_ROOT)/unit/src/unit.c | env
	$(CC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

-include $(sort $(OBJ:.o=.d) $(TEST_OBJ:.o=.d))
