# =============================================================================
# 状態ベクトル量子回路シミュレータ (C++/CUDA) Makefile
#
#   cpu       : CPU(OpenMP)版のベンチ実行体をビルド(この環境でビルド可)
#   test      : CPU 版で pytest 相当のテストをビルド&実行(この環境の検証手段)
#   bench     : cpu と同じ(CPU ベンチ)
#   gpu       : CUDA 版ベンチをビルド(nvcc が必要。GPU マシンでのみ)
#   test-gpu  : CUDA 版でテストをビルド&実行(nvcc が必要)
#   bench-gpu : CUDA 版ベンチ(nvcc が必要)
#   clean     : 生成物削除
#
#   nvcc が無い環境では gpu/test-gpu/bench-gpu は警告を出してスキップし、
#   cpu/test は常に動作する。
# =============================================================================

CXX      := g++
CXXFLAGS := -O3 -march=native -std=c++17 -fopenmp -Iinclude -Wall
NVCC     := $(shell command -v nvcc 2>/dev/null)
CUARCH   ?= sm_70
NVCCFLAGS := -O3 -std=c++17 -Iinclude -arch=$(CUARCH) -Xcompiler -fopenmp

BUILD := build

# バックエンド非依存の共通ソース(CPU/GPU 両方でリンク)
COMMON_SRC := src/circuits.cpp src/sampling.cpp src/entropy.cpp src/simulator_common.cpp
CPU_SRC    := src/statevector_cpu.cpp $(COMMON_SRC)

.PHONY: all cpu bench test gpu bench-gpu test-gpu clean

all: cpu

# ----- CPU (OpenMP) : この環境でビルド・実行可能 ----------------------------
cpu bench: $(BUILD)/bench_cpu
	@echo "ビルド完了: $(BUILD)/bench_cpu"

$(BUILD)/bench_cpu: bench/main_bench.cpp $(CPU_SRC) | $(BUILD)
	$(CXX) $(CXXFLAGS) $^ -o $@

test: $(BUILD)/test_cpu
	@echo "===== CPU テスト実行 ====="
	@./$(BUILD)/test_cpu

$(BUILD)/test_cpu: tests/test_statevector.cpp $(CPU_SRC) | $(BUILD)
	$(CXX) $(CXXFLAGS) $^ -o $@

# ----- GPU (CUDA) : nvcc がある環境でのみ ----------------------------------
GPU_SRC := src/statevector_gpu.cu $(COMMON_SRC)

gpu bench-gpu:
ifeq ($(NVCC),)
	@echo "[skip] nvcc が見つかりません。GPU マシンで 'make gpu' を実行してください。"
else
	@mkdir -p $(BUILD)
	$(NVCC) $(NVCCFLAGS) bench/main_bench.cpp $(GPU_SRC) -o $(BUILD)/bench_gpu
	@echo "ビルド完了: $(BUILD)/bench_gpu"
endif

test-gpu:
ifeq ($(NVCC),)
	@echo "[skip] nvcc が見つかりません。GPU マシンで 'make test-gpu' を実行してください。"
else
	@mkdir -p $(BUILD)
	$(NVCC) $(NVCCFLAGS) tests/test_statevector.cpp $(GPU_SRC) -o $(BUILD)/test_gpu
	@echo "===== GPU テスト実行 ====="
	@./$(BUILD)/test_gpu
endif

$(BUILD):
	@mkdir -p $(BUILD)

clean:
	rm -rf $(BUILD)
