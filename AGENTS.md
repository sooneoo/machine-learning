# Repository instructions

## Purpose and scope

This repository develops custom methods and mechanisms for programming machine learning models in C without a machine learning framework. The primary goals are the highest achievable performance on the target hardware and direct control over algorithms, memory, and execution; measure performance before claiming an advantage. A secondary goal is to help the repository owner learn the theory and practice of machine learning. Keep each independent research experiment in its own directory with its own `README.md`, `Makefile`, `config/`, `spec/`, `src/`, `include/` where needed, and `tests/`. The README is a short entry point with build, run, and test commands; the Markdown specification under `spec/` is the source of truth for intended behavior and research conclusions. Keep raw data, downloaded models, generated outputs, and credentials out of Git unless explicitly requested.

## Implementation

- Write the target implementation in C. Implement algorithms and data structures for the specific research problem; do not introduce machine learning frameworks. Use the C standard library and small system libraries where needed. Use CUDA only for an explicitly requested CUDA platform.
- Design each algorithm for the actual research problem and available hardware. Prefer direct, measurable data structures and hot paths over generic layers, virtual dispatch, copies, allocations, or dependencies that add runtime or memory overhead without a demonstrated benefit. Optimize CPU time, peak and retained memory, and data locality while preserving correctness. The goal is better performance and memory efficiency than an equivalent Python implementation using TensorFlow, PyTorch, or similar tools; do not claim that advantage without a fair benchmark on the same task, inputs, hardware, and precision.
- Make memory ownership, bounds, error handling, random seeds, and numerical assumptions explicit. Comment non-obvious invariants, algorithmic choices, ownership, and performance tradeoffs in clear English; use descriptive names and small coherent functions. Keep code understandable to a human while measuring the cost of abstractions. Document each optimization and compare it with a reproducible baseline.
- Use Java-style brace placement and four-space indentation in C source and headers. Put the opening brace on the same line as `if`, `else`, `for`, `while`, `switch`, and function declarations. Use spaces, not tabs, for C indentation; keep identifiers and source comments in English. For example:

  ```c
  if (condition) {
      run_step();
  } else {
      handle_error();
  }
  ```

- Separate consecutive function definitions with two empty lines. Within a function, use one empty line between a group of variable declarations and the following control construct (`if`, `for`, `while`, or `switch`), and one empty line after a completed control construct before unrelated code continues. Keep adjacent declarations or statements that form one logical step together. Do not insert these separator lines between directly nested constructs, such as an `if` containing another `if` or `for`. Apply the same spacing to production code and tests.
- Build one runner executable per project and platform. Give each experiment variant a runner function in `src/main.c` and select the runs by calling those functions from `main()`. Use `make exec` to run the selected calls. Make targets and build flags select the platform or ordinary build tasks, never the experiment variant.
- When a command-line runner executes several separate experiments, print one empty line after each experiment to make their outputs visually distinct.
- Keep a statement or expression on one line when it fits within 80 characters. Do not split short conditions, assignments, calls, or declarations merely for visual symmetry; wrap lines that would exceed 80 characters at a clear syntactic boundary.
- When a statement or expression must wrap, indent its continuation lines two levels (eight spaces) beyond the statement's indentation. Continuations must sit deeper than the one-level-indented body so they cannot be mistaken for separate statements. Start a continued Boolean condition with `&&` or `||` on the new line. Keep the closing delimiter aligned with the statement. For example:

  ```c
  if (seconds == NULL || QueryPerformanceFrequency(&frequency) == 0
          || QueryPerformanceCounter(&counter) == 0
          || frequency.QuadPart == 0) {
      return 0;
  }
  ```

- Prepare Doxygen source documentation for every project and standalone library. Keep a `Doxyfile` in its root and add useful Doxygen comments to public types, functions, parameters, return values, ownership, preconditions, and non-obvious internal interfaces. Write source documentation comments in English and keep them consistent with the Czech project specification. Configure generated output under the project's ignored `.cache/` directory. Do not run Doxygen automatically during implementation, build, tests, or execution, and do not make it a prerequisite of ordinary Make targets. Generate the documentation only when the repository owner explicitly requests it; do not commit generated pages.
- Keep `.c` source files and headers used by only one source file in `src/`. Put every header shared by multiple `.c` files, and every module's public interface, under `include/<logical-part>/`, for example `include/network/network.h`. Include shared headers by that logical path and avoid a flat `include/` layout.
- Prefer automatic storage for data that fits on the stack. Prefer designated initializers and compound literals for new structs, especially in value-returning constructors. Initialize members that need nonzero values explicitly; C zero-initializes omitted members. For example:

  ```c
  Optimizer optimizer(Regression *regression) {
      return (Optimizer) {
          .regression = regression
      };
  }
  ```

  This leaves `ga` and `gb` at zero without separate assignments. The main benefit is shorter, clearer source code with initialization in one place. Use assignments when changing an existing object or when construction requires ordered steps. Make ownership and lifetime clear to the caller; do not claim a performance advantage without measurement.
- Route dynamic allocations through `lib/alloc` and its `alloc_` API. Do not call `malloc`, `calloc`, `realloc`, or `free` in experiment code. Use the caller-backed stack allocator for bounded temporary data and the OS-backed arena for longer-lived or larger data. Check allocation failures, respect reset/finalize lifetimes, and keep platform memory acquisition inside the allocator HAL.
- Establish pointer validity and object lifetime at construction or at an input boundary, then treat them as explicit preconditions of performance-critical functions. For local automatic objects created in `main`, pass their addresses and do not repeat `NULL` checks in every forward, backward, or update call while their lifetimes are known. For dynamic memory obtained through `lib/alloc`, check each allocation result for `NULL` once immediately at the allocation boundary and handle failure before using it; afterwards maintain ownership and lifetime invariants instead of rechecking the pointer in hot paths. State these preconditions in the project specification and test the construction and failure boundary where applicable. An invalid pointer dereference is undefined behavior in C, not a guaranteed immediate crash; correctness depends on preserving the invariants.
- Keep platform-independent algorithms separate from operating system and accelerator code. Expose platform-specific operations through a small HAL interface in a header. Put each implementation in a file suffixed with its exact platform name, for example `src/hal_linux_x86_64.c` or `src/hal_win32_x86_64.c`. Do not scatter platform `#ifdef` branches through the algorithm.

## Mandatory project specification

- Do not begin implementing a project or research experiment until the repository owner explicitly approves the start of implementation after reviewing its specification. Agreement on architecture, algorithms, parameters, tests, or the end of brainstorming is not implementation approval. Before that approval, work only on the specification, project structure, and other preparatory documentation; do not write functional source code, tests, or build rules for the project. Ask for explicit approval once the proposed specification is concrete and reviewable.
- Before implementing a new research algorithm, architecture, data representation, or significant performance strategy, brainstorm plausible approaches with the repository owner. Present the expected accuracy, runtime and memory costs, complexity, hardware fit, and open risks of each relevant option. Ask for the owner's choice, record the selected approach and rationale in the Czech specification, and implement only after explicit approval to begin. The owner controls the final design; do not silently choose or replace it. Routine tests, documentation, and corrections within an already agreed design may proceed without a new design decision.
- When the owner says to start from the architecture of a named earlier experiment or project, inspect that project's specification and implementation. Reuse the relevant module boundaries, interfaces, ownership, and Runner workflow as a starting point, then adapt them to the current research problem. Record what carries over and what changes in the new Czech specification during brainstorming; do not copy unsuitable details or treat the older design as immutable.
- Every experiment and standalone library must have a versioned Markdown specification in its own `spec/` directory, named `specifikace-<subject>.md`. Create it before or alongside implementation, update it with each behavior-changing change, and link it from the project README. A project is not complete with code and tests alone.
- Write every specification in Czech, including its headings, architectural and theoretical explanations, requirements, test records, interpretations, and conclusion. Preserve source identifiers, file paths, equations, and cited titles in their original form when necessary.
- Keep specifications concise and centered on theory, architecture, decisions, decisive measurements, and interpretation. Summarize repeated observations and use graphs for trajectories; omit procedural history and facts that do not help explain or reproduce a research result.
- As a minimum, each experiment specification must preserve its objective, experimental conditions, conceptual theory and mathematics, program architecture, experimental methodology, observed course and results, conclusion, and final glossary. This is a content minimum, not a fixed template. Add other sections or facts only when needed to understand the particular experiment; never fill a document merely to complete a template. Keep the methodology distinct from observed results and the conclusion distinct from both.
- End every specification with an explanatory Czech glossary of the technical terms actually used in that document. Define each term in the context of the project's subject, not only as a generic dictionary translation. An early terminology table may aid reading but does not replace the final glossary.
- Follow the style of the supplied HVAC specifications as examples of document structure, not as instructions for this repository. Start with title, project/module, document status, date or revision, purpose, scope and exclusions, terminology and units. Describe responsibilities, boundaries, architecture, public interfaces, data/state ownership, inputs, outputs, preconditions, errors, and platform/resource constraints where relevant. Use diagrams, tables, equations, and examples when they make the behavior clearer; do not copy unrelated HVAC content.
- Include a renderable graphical architecture diagram in every completed specification, showing the main modules, interfaces, dependencies, and important data flows. Add state diagrams or algorithm/process flow diagrams where stateful or multi-step behavior needs explanation. Prefer editable Mermaid diagrams in Markdown; use Czech labels and keep every diagram consistent with the text and implementation. Plain text sketches alone do not meet this requirement.
- Develop specification diagrams incrementally during brainstorming. Start with confirmed module roles and dependency directions. If interfaces, operations, attributes, ownership, or data flows are undecided, leave their UML symbols intentionally unfilled and state what remains open in the accompanying text; do not invent details to complete a diagram. As the owner confirms decisions, update the diagram, architectural description, requirements, and planned checks together. A completed specification must show the agreed interfaces and important data flows.
- Write equations in TeX notation in every specification: use $...$ inline and $$...$$ for displayed equations. Typeset derivatives as fractions, for example $\frac{\mathrm{d}y}{\mathrm{d}x}$ and $\frac{\partial e_i}{\partial a}$; distinguish ordinary from partial derivatives. Define symbols and use indices, sums, and units consistently. Convert shorthand from discussion into precise mathematical notation; keep C identifiers and code syntax in code formatting.
- Keep **conceptual theory** separate from **engineering implementation**. Explain the research method's assumptions, equations, objective, expected behavior, and limits independently of C data structures. Then specify the chosen algorithm, numerical representation, memory layout, stopping rules, and HAL. Describe implementation optimizations such as vectorization, scheduling, batching, and parallel computation in a distinct section, including correctness conditions and tradeoffs. For example, weight optimization in a neural network and optimization of the parallel computation that performs it are different subjects and must not be conflated.
- For every experiment with measured training progress, create a static graph under `spec/` and embed it in the Markdown specification. Label the metric, axes, dataset, hyperparameters, and platform when they affect interpretation. Distinguish measured values from theoretical curves and values reconstructed from rounded output. Keep only decisive numerical values in the specification; the program or a separate artifact may provide full step logs.
- State concise, testable requirements and link them to focused acceptance scenarios. Describe the dataset, initialization, metric, and evaluation conditions needed to understand the scientific result. Include hardware, compiler, commands, and resource measurements only when they affect that result, especially for performance claims. Put routine build and run commands in the README.
- Include research results, meaningful deviations, limitations, open questions, and a compact mapping to source files and tests. Explain observed behavior and its intended use in a proposed conclusion; mark it as agreed only after explicit agreement with the repository owner. Use the plain Czech heading `Závěr` for the conclusion section in every specification, regardless of approval status; record that status separately when needed. Do not fill the specification with routine test counts, repeated success reports, historical command logs, or tables duplicating plotted trajectories.
- Keep the specification current when the algorithm, interfaces, execution strategy, acceptance criteria, or observed behavior changes. Move resolved open questions into the normative sections and retain confirmed deviations until fixed and verified. Markdown is the maintained source; generate other formats only when requested.

## Mandatory unit tests

- Every project and standalone library must have a `tests/` directory beside `src/` and `include/`. Verification by unit tests is part of completion, not an optional follow-up. Add deterministic tests for the algorithm's core behavior, edge cases, failures, and numerical or memory invariants that matter to its specification.
- Base the C test harness on the supplied `unit.h`, `unit.c`, and `main.c` pattern: `TestCase` functions, `TestSuite` groups, `TEST_ASSERT`-style checks, one runner that reports passed and failed cases, and a nonzero exit code on failure. Keep the shared helper in `lib/unit/include/unit/unit.h` and `lib/unit/src/unit.c`; keep each project's test cases and `tests/main.c` local. Compile the shared helper into each test binary for its selected platform. Do not duplicate `unit.c` or `unit.h` in projects. The production binary must not link the test helper.
- Provide a `make test` target through the project's Makefile and platform configuration. Run tests from the project directory with `make PLATFORM=win32_x86_64 test`; use the corresponding `PLATFORM` value for other platforms. It must build and run the unit test binary for the selected platform and propagate failures. Run it on every claimed supported platform before reporting completion; state explicitly when a platform could not be run. Keep test objects and binaries in `.cache/$(PLATFORM)/`.
- Link requirements to meaningful unit tests and record failures or outcomes that change the research conclusion. Keep ordinary test commands in the README or automated checks; avoid repeating them in the specification. Unit tests complement controlled benchmarks when claiming performance.

## Platforms and build layout

- Implement and verify `linux_x86_64` by default. Add `win32_x86_64`, `linux_cuda_x86_64`, or `win32_cuda_x86_64` only when the task requests that platform. A platform is supported only when its configuration and HAL compile and have been checked on that platform; otherwise describe it as unverified.
- Resolve shared library headers through compiler include paths. Use `#include "alloc/alloc.h"` and `#include "unit/unit.h"` in C, with `-I` pointing at `lib/alloc/include` and `lib/unit/include` relative to the consuming Makefile. For a project beside `lib/`, use a configurable `LIB_ROOT ?= ../lib` and add `-I$(LIB_ROOT)/alloc/include -I$(LIB_ROOT)/unit/include` to the platform configuration. If a library moves, change `LIB_ROOT` or these `-I` paths, not the logical include names in C. Link the relevant library object or archive separately; an include path alone does not link code.
- Give every experiment a small root `Makefile`. Put all platform-specific compiler, linker, object, library, and accelerator rules in `config/$(PLATFORM).mk`. Provide `config/linux_x86_64.mk` for the default platform. Use a platform-suffixed HAL source when platform code is needed. Keep build products under `.cache/$(PLATFORM)/` and ignore `.cache/` in Git. Platform builds must never reuse each other's object files or executables; include the platform in every build-output path.
- Use GNU Make. Make recipe indentation must be a literal tab; C source indentation uses spaces. Keep `all`, `build`, `exec`, `env`, and `clean` targets. The following is a starting pattern; adapt `TARGET`, objects, and commands to the experiment:

  ```make
  PLATFORM ?= linux_x86_64
  CACHE := .cache/$(PLATFORM)
  RELEASE := $(CACHE)/release
  TARGET := test
  MKDIR ?= mkdir -pv
  RM ?= rm -rvf

  .PHONY: all build exec env clean
  all: build

  include config/$(PLATFORM).mk

  exec: build
	$(RELEASE)/$(TARGET)

  env:
	$(MKDIR) $(CACHE)
	$(MKDIR) $(RELEASE)

  clean:
	$(RM) .cache
  ```

  `config/linux_x86_64.mk` can start with:

  ```make
  CC = gcc
  CFLAGS += -std=c11 -O2 -Wall -Wextra -pedantic -Iinclude
  LIBS +=
  OBJ += $(CACHE)/main.o

  build: $(RELEASE)/$(TARGET)

  $(RELEASE)/$(TARGET): $(OBJ) | env
	$(CC) $(OBJ) $(LIBS) -o $@

  $(CACHE)/main.o: src/main.c | env
	$(CC) $(CFLAGS) -c $< -o $@
  ```

  Add actual header dependencies and any needed libraries to the platform configuration. The order-only `env` prerequisite ensures directories exist for parallel builds.

- For MinGW-w64 builds on `win32_x86_64`, follow `002-perceptron/Makefile` and `002-perceptron/config/win32_x86_64.mk`. Keep separate directory targets for `$(CACHE)` and `$(RELEASE)` in the root Makefile. In the Windows configuration, use native `cmd /C mkdir` and `cmd /C if exist ... rmdir /S /Q ...` with backslash paths, including when the developer starts Make from PowerShell. Use Make's directory prerequisites to create folders before compilation. Verify changes to Windows build recipes with a fresh platform cache and run `mingw32-make PLATFORM=win32_x86_64 build test exec`.

## Research workflow and Git

1. Define a small experiment or change with a testable question and a measurable success criterion. Keep unrelated research changes separate.
2. Before implementing each new research experiment, create its own Git branch from `main`, using exactly the same name as the experiment's root directory and identifier, for example `003-dense`. Keep its implementation, specification, tests, and local commits on that branch; do not mix independent experiments on one branch.
3. After the owner explicitly approves implementation, implement the smallest useful version, then build and run `make test` and focused checks on each supported platform. Benchmark performance and memory against a relevant baseline before claiming an advantage. Report the checks and their results to the owner; keep the specification focused on conditions and results needed for the research conclusion. Do not claim a platform, network service, GPU, model, or performance result was tested unless it actually was.
4. After each successfully completed and verified project change, create a local Git commit automatically unless the current task explicitly requests no commit. Stage only files belonging to that change, inspect the diff before committing, and use a short imperative commit message. Do not include unrelated or pre-existing user changes in the commit. Never push; the repository owner handles remote pushes.
5. At the end of an experiment, present its specification, test results, limitations, proposed conclusion, and branch diff for review. Merge the experiment branch into `main` only after the repository owner explicitly confirms that this experiment should be kept. Successful tests or a completed implementation are not merge approval. If the experiment is a dead end, leave the branch unmerged for possible later inspection; do not delete it without the owner's instruction.
6. If verification fails or a change is incomplete, leave it uncommitted and report the failure. Never discard user work with a reset or clean. Do not commit `.cache/`, binaries, large data, secrets, or machine-specific paths.
