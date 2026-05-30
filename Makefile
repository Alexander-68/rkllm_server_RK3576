CXX ?= g++
CXXFLAGS ?= -std=c++11 -O2 -Wall -Wextra -I. -I../rkllm_api_src
LDFLAGS ?=
LDLIBS ?= -lrkllmrt -lpthread

TARGET := rkllm_server
SOURCES := server.cpp

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SOURCES) httplib.h json.hpp ../rkllm_api_src/rkllm.h
	$(CXX) $(CXXFLAGS) $(SOURCES) $(LDFLAGS) $(LDLIBS) -o $@

clean:
	rm -f $(TARGET)
