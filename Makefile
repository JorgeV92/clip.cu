BUILD ?= build

.PHONY: configure build test clean cpu cuda

configure:
	cmake -S . -B $(BUILD)

build: configure
	cmake --build $(BUILD) -j

test: build
	ctest --test-dir $(BUILD) --output-on-failure

cpu:
	cmake -S . -B $(BUILD)-cpu -DCLIPCU_ENABLE_CUDA=OFF
	cmake --build $(BUILD)-cpu -j
	ctest --test-dir $(BUILD)-cpu --output-on-failure

cuda:
	cmake -S . -B $(BUILD)-cuda -DCLIPCU_ENABLE_CUDA=ON -DCLIPCU_REQUIRE_CUDA=ON
	cmake --build $(BUILD)-cuda -j

clean:
	rm -rf build build-* cmake-build-*
