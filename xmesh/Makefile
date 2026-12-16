UNAME_S := $(shell uname -s)

CXX      ?= g++
CXXFLAGS ?= -O3 -fPIC -std=c++17 -Wall -Wextra -Wno-missing-field-initializers

ifeq ($(UNAME_S),Linux)
  LDFLAGS ?= -libverbs -lpthread
  RPATH_FLAG := -Wl,-rpath,'$$ORIGIN'
  SHLIB_FLAGS := -shared
else
  LDFLAGS ?= -lpthread
  RPATH_FLAG := -Wl,-rpath,@loader_path
  SHLIB_FLAGS := -shared -Wl,-install_name,@rpath/libxmesh_ibverbs.so
endif

TARGET    := libxmesh_ibverbs.so
PROBE     := xmesh_probe
UNIT_TEST := test_xmesh_unit

.PHONY: all clean test_graph_proxy

all: $(TARGET) $(PROBE) $(UNIT_TEST)

$(TARGET): xmesh_ibverbs.cpp xmesh_ibverbs.h
	$(CXX) $(CXXFLAGS) $(SHLIB_FLAGS) -o $@ xmesh_ibverbs.cpp $(LDFLAGS)

$(PROBE): xmesh_probe.cpp xmesh_ibverbs.h $(TARGET)
	$(CXX) $(CXXFLAGS) -o $@ xmesh_probe.cpp -L. -lxmesh_ibverbs $(RPATH_FLAG) $(LDFLAGS)

$(UNIT_TEST): test_xmesh_unit.cpp xmesh_ibverbs.h $(TARGET)
	$(CXX) $(CXXFLAGS) -o $@ test_xmesh_unit.cpp -L. -lxmesh_ibverbs $(RPATH_FLAG) $(LDFLAGS)

test_graph_proxy: $(UNIT_TEST)
	./$(UNIT_TEST)

clean:
	rm -f $(TARGET) $(PROBE) $(UNIT_TEST)
