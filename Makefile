CXX      := g++
MPICXX   := mpicxx
CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -fopenmp -Iinclude
BUILD    := build

CORE_SRC := src/loader.cpp src/validator.cpp src/scheduler.cpp

.PHONY: all scheduler executor bench test tsan clean

all: scheduler bench test

$(BUILD):
	mkdir -p $(BUILD)

scheduler: $(BUILD)
	$(CXX) $(CXXFLAGS) $(CORE_SRC) src/scheduler_main.cpp -o $(BUILD)/scheduler

executor: $(BUILD)
	$(MPICXX) $(CXXFLAGS) $(CORE_SRC) src/executor_mpi_main.cpp -o $(BUILD)/executor

bench: $(BUILD)
	$(CXX) $(CXXFLAGS) $(CORE_SRC) benchmarks/bench_main.cpp -o $(BUILD)/scheduler_bench

test: $(BUILD)
	$(CXX) $(CXXFLAGS) $(CORE_SRC) tests/test_scheduler.cpp -o $(BUILD)/test_scheduler
	./$(BUILD)/test_scheduler

tsan: $(BUILD)
	$(CXX) -std=c++17 -O1 -g -fsanitize=thread -fopenmp -Iinclude $(CORE_SRC) tests/test_scheduler.cpp -o $(BUILD)/test_scheduler_tsan
	./$(BUILD)/test_scheduler_tsan

clean:
	rm -rf $(BUILD)
