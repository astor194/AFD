CXX      ?= g++
CXXFLAGS ?= -O3 -fPIC -std=c++17 -Wall -Wextra -Wno-missing-field-initializers
LDFLAGS  ?= -libverbs -lpthread

TARGET   := libxmesh_ibverbs.so
PROBE    := xmesh_probe

.PHONY: all clean

all: $(TARGET) $(PROBE)

$(TARGET): xmesh_ibverbs.cpp xmesh_ibverbs.h
	$(CXX) $(CXXFLAGS) -shared -o $@ xmesh_ibverbs.cpp $(LDFLAGS)

$(PROBE): xmesh_probe.cpp xmesh_ibverbs.h $(TARGET)
	$(CXX) $(CXXFLAGS) -o $@ xmesh_probe.cpp -L. -lxmesh_ibverbs -Wl,-rpath,'$$ORIGIN' $(LDFLAGS)

clean:
	rm -f $(TARGET) $(PROBE)
