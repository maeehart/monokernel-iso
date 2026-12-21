CC          ?= gcc
CFLAGS      ?= -std=c99 -Wall -Wextra -Werror -Wpedantic -O3 -ffast-math
BASE_CFLAGS ?= -std=c99 -Wall -Wextra -Werror -Wpedantic -O2
LDFLAGS     ?= -lm
GL_LDFLAGS  ?= -lEGL -lGLESv2 -lX11 -lm

CORE_SRC   := core/monokernel.c
RENDER_SRC := render/renderer_gles3.c render/platform_app.c

.PHONY: all test bench shots run apk clean

all: build/test_core build/bench_core build/iso_app

build:
	mkdir -p build

build/test_core: $(CORE_SRC) tests/test_core.c core/monokernel.h | build
	$(CC) $(BASE_CFLAGS) -Icore $(CORE_SRC) tests/test_core.c -o $@ $(LDFLAGS)

build/bench_core: $(CORE_SRC) bench/bench_core.c core/monokernel.h | build
	$(CC) $(CFLAGS) -march=native -Icore $(CORE_SRC) bench/bench_core.c -o $@ $(LDFLAGS)

build/iso_app: $(CORE_SRC) $(RENDER_SRC) core/monokernel.h render/renderer_gles3.h render/tactical_ui.h $(wildcard render/kernels/*/*.h) | build
	$(CC) $(BASE_CFLAGS) -Icore -Irender $(CORE_SRC) $(RENDER_SRC) -o $@ $(GL_LDFLAGS)

test: build/test_core
	./build/test_core

bench: build/bench_core
	./build/bench_core

shots: build/iso_app
	./build/iso_app --headless --shots build

run: build/iso_app
	./build/iso_app

apk:
	./android/build_apk.sh

clean:
	rm -rf build
