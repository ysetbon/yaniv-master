CXXFLAGS ?= -O3 -march=native -mprefer-vector-width=512 -ffast-math -std=c++20 -pthread -fopenmp -Wall -Wno-stringop-overflow -Wno-psabi
all: build/eval build/train
build/%: %.cpp $(wildcard *.hpp)
	mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ $<
