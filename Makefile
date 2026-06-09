CXX      := g++
CXXFLAGS := -std=c++17 -Wall -Wextra -Wpedantic -I. -Iinclude -Iexternal
LDFLAGS  :=
LDLIBS   := -lz

# Optional OpenMP support (enabled by default).
# Disable with: make USE_OPENMP=0
# On macOS, install runtime first: brew install libomp
USE_OPENMP ?= 1
UNAME_S    := $(shell uname -s)
OPENMP_CXXFLAGS :=
OPENMP_LDFLAGS  :=

ifeq ($(USE_OPENMP),1)
	ifeq ($(UNAME_S),Darwin)
		OPENMP_CXXFLAGS += -Xpreprocessor -fopenmp
		OPENMP_LDFLAGS  += -lomp

		HOMEBREW_PREFIX := $(shell brew --prefix 2>/dev/null)
		ifneq ($(HOMEBREW_PREFIX),)
			OPENMP_CXXFLAGS += -I$(HOMEBREW_PREFIX)/opt/libomp/include
			OPENMP_LDFLAGS  += -L$(HOMEBREW_PREFIX)/opt/libomp/lib
		endif
	else
		OPENMP_CXXFLAGS += -fopenmp
		OPENMP_LDFLAGS  += -fopenmp
	endif
endif

# Build modes
ifeq ($(MODE), debug)
  CXXFLAGS += -g3 -O0 -DDEBUG -fsanitize=address,undefined
  LDFLAGS  += -fsanitize=address,undefined
else
	CXXFLAGS += -O3 -DNDEBUG -march=native
endif

CXXFLAGS += $(OPENMP_CXXFLAGS)
LDFLAGS  += $(OPENMP_LDFLAGS)

# ---------------------------------------------------------------------------
# Optional NVIDIA CUDA GPU backend (requires CUDA toolkit + nvcc in PATH).
# Enable with: make USE_CUDA=1
# Target architecture: sm_120 = RTX 5090 / Blackwell (default).
# Override with: make USE_CUDA=1 CUDA_ARCH=sm_89   (Ada, e.g. RTX 4090)
#                make USE_CUDA=1 CUDA_ARCH=native   (auto-detect at compile time)
# ---------------------------------------------------------------------------
USE_CUDA   ?= 0
CUDA_ARCH  ?= sm_120
NVCC       := nvcc
# Optimisation flags for nvcc: --use_fast_math trades denormals/NaN for speed
# (safe here: the renderer clamps values before writing).
NVCCFLAGS  := -std=c++17 -O3 --use_fast_math \
              -arch=$(CUDA_ARCH) \
              -I. -Iinclude -Iexternal \
              -Xcompiler "$(OPENMP_CXXFLAGS)"
# Limit registers to 96 to allow 2 blocks/SM despite the heavy Kerr kernel.
# Excess registers spill to L1 (256 KB / SM on Blackwell) — faster than DRAM.
NVCCFLAGS  += --maxrregcount=96

ifeq ($(USE_CUDA),1)
  CXXFLAGS  += -DUSE_CUDA
  NVCCFLAGS += -DUSE_CUDA
  LDLIBS    += -lcuda -lcudart -lcurand
  # Linker needs to find the CUDA runtime. Resolve CUDA_HOME from nvcc.
  CUDA_HOME := $(shell dirname $$(dirname $$(which nvcc 2>/dev/null)))
  LDFLAGS   += -L$(CUDA_HOME)/lib64 -L$(CUDA_HOME)/lib
endif

# Directories
SRC_DIR   := src
INC_DIR   := include
TEST_DIR  := tests
BUILD_DIR := build
TMP_DIR   := $(BUILD_DIR)/tmp
BIN_DIR   := $(BUILD_DIR)/bin

# Keep compiler/tool temporary files inside the build tree.
export TMPDIR := $(abspath $(TMP_DIR))
export TMP    := $(TMPDIR)
export TEMP   := $(TMPDIR)

TARGET      := $(BIN_DIR)/singularity
TEST_TARGET := $(BIN_DIR)/singularity_tests

# Sources & objects (CPU)
SRCS := $(shell find $(SRC_DIR) -name '*.cpp')
OBJS := $(patsubst $(SRC_DIR)/%.cpp, $(BUILD_DIR)/%.o, $(SRCS))

# CUDA sources (excluded from CPU build when USE_CUDA=0)
ifeq ($(USE_CUDA),1)
  CUDA_SRCS := $(shell find $(SRC_DIR)/cuda -name '*.cu')
  CUDA_OBJS := $(patsubst $(SRC_DIR)/%.cu, $(BUILD_DIR)/%.cu.o, $(CUDA_SRCS))
else
  CUDA_SRCS :=
  CUDA_OBJS :=
  # Exclude cuda/ .cpp stubs from CPU build (there are none, but guard anyway)
  SRCS := $(filter-out $(SRC_DIR)/cuda/%, $(SRCS))
  OBJS := $(filter-out $(BUILD_DIR)/cuda/%, $(OBJS))
endif

TEST_SRCS := $(shell find $(TEST_DIR) -name '*.cpp')
TEST_OBJS := $(patsubst $(TEST_DIR)/%.cpp, $(BUILD_DIR)/tests/%.o, $(TEST_SRCS))

# Dependency files (auto-generated, track header changes)
DEPS := $(OBJS:.o=.d) $(TEST_OBJS:.o=.d)

# Targets

.PHONY: all clean debug test cuda dirs

all: dirs $(TARGET)

debug:
	$(MAKE) MODE=debug

cuda:
	$(MAKE) USE_CUDA=1

$(TARGET): $(OBJS) $(CUDA_OBJS)
	@mkdir -p $(BIN_DIR) $(TMP_DIR)
ifeq ($(USE_CUDA),1)
	# Use g++ as the final linker; nvcc objects link cleanly with it as long as
	# we pass the CUDA stub lib (-lcudart) and the device runtime.
	$(CXX) $(LDFLAGS) -L$(CUDA_HOME)/lib64 -L$(CUDA_HOME)/lib \
	    $^ -o $@ $(LDLIBS)
else
	$(CXX) $(LDFLAGS) $^ -o $@ $(LDLIBS)
endif

TEST_RUNNER_SRC := $(TEST_DIR)/test_main.cpp
TEST_RUNNER_OBJ := $(BUILD_DIR)/tests/test_main.o
TEST_OBJS_NO_RUNNER := $(filter-out $(TEST_RUNNER_OBJ), $(TEST_OBJS))

$(TEST_TARGET): $(TEST_RUNNER_OBJ) $(TEST_OBJS_NO_RUNNER) $(filter-out $(BUILD_DIR)/main.o, $(OBJS))
	@mkdir -p $(BIN_DIR) $(TMP_DIR)
	$(CXX) $(LDFLAGS) $^ -o $@ $(LDLIBS)

test: dirs $(TEST_TARGET)
	./$(TEST_TARGET)

# Compile CPU src/
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp
	@mkdir -p $(dir $@) $(TMP_DIR)
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

# Compile CUDA src/ (nvcc, object per .cu file)
$(BUILD_DIR)/%.cu.o: $(SRC_DIR)/%.cu
	@mkdir -p $(dir $@) $(TMP_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

# Compile tests/
$(BUILD_DIR)/tests/%.o: $(TEST_DIR)/%.cpp
	@mkdir -p $(dir $@) $(TMP_DIR)
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

dirs:
	@mkdir -p $(BUILD_DIR) $(TMP_DIR) $(BIN_DIR) output/frames

clean:
	rm -rf $(BUILD_DIR)

# Include auto-generated dependency rules
-include $(DEPS)
