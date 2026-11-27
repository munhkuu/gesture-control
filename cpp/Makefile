# Build the C++ live program. Needs g++ (C++20), make, curl and unzip.
#   make deps     -> download ONNX Runtime 1.20.1 (NuGet package, SHA-256 checked) into third_party/
#   make          -> build/gesture-live (runs `make deps` first if needed)
#   make test     -> regenerate golden data with Python, then check C++ against it
CXX      ?= g++
ORT      := third_party/onnxruntime
ORT_VER  := 1.20.1
ORT_URL  := https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/$(ORT_VER)/microsoft.ml.onnxruntime.$(ORT_VER).nupkg
ORT_SHA  := 9c32108e9a1c78b090a95c2a219f244dd5f067d4caf68fb0f967103f3f20839c
ORT_LIB  := $(ORT)/lib/libonnxruntime.so
# Python with gesture_control installed: the repo's .venv if there is one, else python3 on PATH.
PYTHON   ?= $(if $(wildcard ../.venv/bin/python),$(abspath ../.venv/bin/python),python3)

CXXFLAGS ?= -O2 -march=x86-64-v2 -g
CXXFLAGS += -std=c++20 -Wall -Wextra -Wno-unused-parameter -Isrc -Ibuild -I$(ORT)/include -MMD -MP
LDFLAGS  += -L$(ORT)/lib -Wl,-rpath,'$$ORIGIN/lib' -Wl,-rpath,'$$ORIGIN/../$(ORT)/lib'
LDLIBS   += -lonnxruntime -lpthread

CORE := src/landmarks.cpp src/settings.cpp src/engine.cpp src/classifier.cpp src/actions.cpp
LIVE := src/camera.cpp src/hand_tracker.cpp src/main.cpp
CORE_O := $(CORE:src/%.cpp=build/%.o)
LIVE_O := $(LIVE:src/%.cpp=build/%.o)

all: build/gesture-live

deps: $(ORT_LIB)

$(ORT_LIB):
	mkdir -p third_party
	curl -fsSL -o third_party/ort.nupkg "$(ORT_URL)"
	echo "$(ORT_SHA)  third_party/ort.nupkg" | sha256sum -c -
	rm -rf $(ORT) && mkdir -p $(ORT)/include $(ORT)/lib
	unzip -q -j -o third_party/ort.nupkg 'build/native/include/*' -d $(ORT)/include
	unzip -q -j -o third_party/ort.nupkg runtimes/linux-x64/native/libonnxruntime.so LICENSE ThirdPartyNotices.txt -d $(ORT)
	mv $(ORT)/libonnxruntime.so $(ORT_LIB)
	ln -sf libonnxruntime.so $(ORT)/lib/libonnxruntime.so.1
	rm third_party/ort.nupkg

build/keycodes.inc: /usr/include/linux/input-event-codes.h | build
	awk '$$1=="#define" && $$2 ~ /^(KEY|BTN)_/ && $$3 ~ /^(0x[0-9a-fA-F]+|[0-9]+)$$/ {printf "{\"%s\", %s},\n", $$2, $$3}' $< > $@

build:
	mkdir -p build

build/actions.o: build/keycodes.inc

$(CORE_O) $(LIVE_O) build/golden_test.o: | $(ORT_LIB)

build/%.o: src/%.cpp | build
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/golden_test.o: tests/golden_test.cpp | build
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/gesture-live: $(CORE_O) $(LIVE_O)
	$(CXX) $(LDFLAGS) $^ -o $@ $(LDLIBS)

build/golden_test: $(CORE_O) build/golden_test.o
	$(CXX) $(LDFLAGS) $^ -o $@

golden:
	cd .. && $(PYTHON) -m gesture_control.export_cpp --golden

test: build/golden_test golden
	GC_ROOT=$(abspath ..) ./build/golden_test

clean:
	rm -rf build

distclean: clean
	rm -rf third_party tests/golden

.PHONY: all deps golden test clean distclean
-include $(wildcard build/*.d)
