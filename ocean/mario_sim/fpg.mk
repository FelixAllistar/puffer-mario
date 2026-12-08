# Run from the repository root: make -f ocean/mario_sim/fpg.mk curriculum
OUT ?= build/mario_sim/fpg
SRC := ocean/mario_sim
CPU := build/mario_sim/runtime/logic_cpu.a
MODULE := build/mario_sim/runtime/cuda_replay.cubin
VERIFY := build/mario_sim/runtime/verify_cuda
NVCC ?= /usr/local/cuda/bin/nvcc
CUDA_ARCH ?= native
.PHONY: all table runtime test pipe transfer curriculum curriculum-test semantic-test
all: $(OUT)/build_table
$(OUT)/test_table: $(SRC)/test_table.cpp $(SRC)/table.h $(SRC)/bank_io.h
	mkdir -p $(OUT)
	clang++ -O2 -std=c++17 -Iocean/mario_sim $< -o $@
.PHONY: table-test
table-test: $(OUT)/test_table
	$(OUT)/test_table
runtime:
	$(MAKE) -f ocean/mario_sim/runtime.mk -j2 cpu gpu
$(CPU) $(MODULE) $(VERIFY) &:
	$(MAKE) -f ocean/mario_sim/runtime.mk -j2 cpu gpu
build/retro/libquicknes.a:
	$(MAKE) -C ocean/retro library
$(OUT)/build_table: $(SRC)/build_table.cpp $(SRC)/table.h $(SRC)/time_reward.h $(SRC)/pipe_start.h $(SRC)/curriculum.h $(CPU) $(wildcard ocean/mario_sim/*.h)
	mkdir -p $(OUT)
	clang++ -O3 -std=c++17 -Iocean/mario_sim $< $(CPU) -o $@
table: $(OUT)/build_table $(MODULE) $(OUT)/curriculum/bank.bin
	$(OUT)/build_table
$(OUT)/build_pipe_bank: $(SRC)/build_pipe_bank.cpp $(SRC)/pipe_start.h $(SRC)/rom_check.h $(wildcard ocean/mario_sim/*.h) $(CPU) build/retro/libquicknes.a
	mkdir -p $(OUT)
	clang++ -O2 -std=c++17 -Iocean/mario_sim -Isrc -Iraylib-5.5_linux_amd64/include -Iocean/retro/nes_emu $< $(CPU) build/retro/libquicknes.a raylib-5.5_linux_amd64/lib/libraylib.a -Wl,--allow-shlib-undefined -lGL -lm -ldl -lpthread -lz -fopenmp -o $@
pipe: $(OUT)/build_pipe_bank $(MODULE) $(VERIFY) $(OUT)/build_table
	$(OUT)/build_pipe_bank $(OUT)/pipe
	$(VERIFY) $(OUT)/pipe/validation/clips.bin > $(OUT)/pipe/cuda_validation.json
	$(OUT)/build_table --bank $(OUT)/pipe/bank.bin --teacher $(OUT)/pipe/teacher/clips.bin --output $(OUT)/pipe_targets.bin --variants 0 --plans 0
$(OUT)/pipe/bank.bin:
	$(MAKE) -f $(SRC)/fpg.mk pipe
$(OUT)/build_curriculum_bank: $(SRC)/build_curriculum_bank.cpp $(SRC)/curriculum.h $(SRC)/pipe_start.h $(SRC)/rom_check.h $(wildcard ocean/mario_sim/*.h) $(CPU) build/retro/libquicknes.a
	mkdir -p $(OUT)
	clang++ -O2 -std=c++17 -Iocean/mario_sim -Isrc -Iraylib-5.5_linux_amd64/include -Iocean/retro/nes_emu $< $(CPU) build/retro/libquicknes.a raylib-5.5_linux_amd64/lib/libraylib.a -Wl,--allow-shlib-undefined -lGL -lm -ldl -lpthread -lz -fopenmp -o $@
curriculum: $(OUT)/build_curriculum_bank $(OUT)/pipe/bank.bin $(MODULE) $(VERIFY) $(OUT)/build_table
	$(OUT)/build_curriculum_bank $(OUT)/curriculum $(OUT)/pipe
	$(VERIFY) $(OUT)/curriculum/validation/clips.bin > $(OUT)/curriculum/cuda_validation.json
	$(OUT)/build_table
$(OUT)/curriculum/bank.bin:
	$(MAKE) -f $(SRC)/fpg.mk curriculum
$(OUT)/test_cpu: $(SRC)/test_cpu.cpp $(wildcard $(SRC)/*.h) $(wildcard ocean/mario_sim/*.h) $(CPU)
	mkdir -p $(OUT)
	clang++ -O2 -std=c++17 -Isrc -Iraylib-5.5_linux_amd64/include $< $(CPU) -o $@
$(OUT)/test_cuda: $(SRC)/test_cuda.cu $(SRC)/mario_sim.cu $(wildcard $(SRC)/*.h) $(wildcard ocean/mario_sim/*.h) $(CPU) $(MODULE)
	mkdir -p $(OUT)
	$(NVCC) -O2 -arch=$(CUDA_ARCH) -std=c++17 -Isrc -Iraylib-5.5_linux_amd64/include $< $(CPU) -L/usr/local/cuda/lib64/stubs -lcuda -o $@
test: table $(OUT)/test_cpu $(OUT)/test_cuda
	$(OUT)/test_cpu
	$(OUT)/test_cuda
$(OUT)/test_curriculum_cpu: $(SRC)/test_curriculum_cpu.cpp $(wildcard $(SRC)/*.h) $(wildcard ocean/mario_sim/*.h) $(CPU)
	clang++ -O2 -std=c++17 -Isrc -Iraylib-5.5_linux_amd64/include $< $(CPU) -o $@
$(OUT)/test_curriculum_cuda: $(SRC)/test_curriculum_cuda.cu $(SRC)/mario_sim.cu $(wildcard $(SRC)/*.h) $(wildcard ocean/mario_sim/*.h) $(CPU) $(MODULE)
	$(NVCC) -O2 -arch=$(CUDA_ARCH) -std=c++17 -Isrc -Iraylib-5.5_linux_amd64/include $< $(CPU) -L/usr/local/cuda/lib64/stubs -lcuda -o $@
curriculum-test: table $(OUT)/test_curriculum_cpu $(OUT)/test_curriculum_cuda
	$(OUT)/test_curriculum_cpu
	$(OUT)/test_curriculum_cuda
$(OUT)/policy.o: $(SRC)/policy.c $(SRC)/policy.h $(SRC)/encoder_cpu.h $(SRC)/policy_shape.h src/puffercpu.c
	mkdir -p $(OUT)
	clang -O3 -std=c11 -c $< -o $@
$(OUT)/sim2rom: $(SRC)/sim2rom.cpp $(SRC)/rom_check.h $(SRC)/pipe_start.h $(SRC)/curriculum.h $(SRC)/policy.h $(SRC)/table.h $(SRC)/observation.h $(SRC)/policy_shape.h $(SRC)/game.h $(OUT)/policy.o $(CPU) build/retro/libquicknes.a
	clang++ -O2 -std=c++17 -Iocean/mario_sim -Isrc -Iraylib-5.5_linux_amd64/include -Iocean/retro/nes_emu $< $(OUT)/policy.o $(CPU) build/retro/libquicknes.a raylib-5.5_linux_amd64/lib/libraylib.a -Wl,--allow-shlib-undefined -lGL -lm -ldl -lpthread -lz -fopenmp -o $@
transfer: $(OUT)/sim2rom
# Go-Explore Phase 1 (no policy): random exploration from restored states, one archive per level.
$(OUT)/go_explore: $(SRC)/go_explore.cpp $(SRC)/game.h $(SRC)/task.h $(SRC)/bank_io.h $(SRC)/logic_cpu.h $(CPU)
	mkdir -p $(OUT)
	clang++ -O3 -std=c++17 -Iocean/mario_sim $< $(CPU) -fopenmp -o $@

$(OUT)/test_parity: $(SRC)/test_parity.cpp $(wildcard $(SRC)/*.h) $(CPU) build/retro/libquicknes.a
	clang++ -O2 -std=c++17 -Iocean/mario_sim -Isrc -Iraylib-5.5_linux_amd64/include -Iocean/retro/nes_emu $< $(CPU) build/retro/libquicknes.a raylib-5.5_linux_amd64/lib/libraylib.a -Wl,--allow-shlib-undefined -lGL -lm -ldl -lpthread -lz -fopenmp -o $@

$(OUT)/build_practice_bank: $(SRC)/build_practice_bank.cpp $(wildcard $(SRC)/*.h) $(OUT)/policy.o $(CPU) build/retro/libquicknes.a
	clang++ -O2 -std=c++17 -Iocean/mario_sim -Isrc -Iraylib-5.5_linux_amd64/include -Iocean/retro/nes_emu $< $(OUT)/policy.o $(CPU) build/retro/libquicknes.a raylib-5.5_linux_amd64/lib/libraylib.a -Wl,--allow-shlib-undefined -lGL -lm -ldl -lpthread -lz -fopenmp -o $@

$(OUT)/test_observation: $(SRC)/test_observation.cpp $(SRC)/observation.h $(SRC)/policy_shape.h
	clang++ -O2 -std=c++17 $< -o $@
$(OUT)/test_encoder $(OUT)/test_encoder_bf16: $(SRC)/test_encoder.cu $(SRC)/encoder.cu $(SRC)/encoder_cpu.h $(SRC)/observation.h $(SRC)/policy_shape.h $(OUT)/policy.o $(CPU) $(wildcard src/*.cu src/*.h)
	$(NVCC) -O2 --threads 2 -arch=$(CUDA_ARCH) -std=c++17 -I. -Isrc -Ivendor -Iraylib-5.5_linux_amd64/include \
		$(if $(findstring bf16,$@),-DFPT_TEST_BF16) \
		-Xcompiler=-fopenmp,-Wno-narrowing,-Wno-multichar --diag-suppress 550 --diag-suppress 68 --diag-suppress 2361 --diag-suppress 1422 \
		$< $(OUT)/policy.o $(CPU) raylib-5.5_linux_amd64/lib/libraylib.a -L/usr/local/cuda/lib64/stubs \
		-lcuda -lcudart -lcublas -lcusolver -lcurand -lnccl -lnvidia-ml -lgomp -lGL -lm -ldl -lpthread -o $@
semantic-test: $(OUT)/test_observation $(OUT)/test_encoder $(OUT)/test_encoder_bf16
	$(OUT)/test_observation build/mario_sim/qualification_v2/main/clips.bin build/mario_sim/qualification_v2/supplement/clips.bin
	$(OUT)/test_encoder
	$(OUT)/test_encoder_bf16

$(OUT)/test_modes: $(SRC)/test_modes.cpp $(wildcard $(SRC)/*.h) $(CPU)
	mkdir -p $(OUT)
	clang++ -O2 -std=c++17 -Isrc -Iraylib-5.5_linux_amd64/include $< $(CPU) -o $@
$(OUT)/test_practice: $(SRC)/test_practice.cpp $(wildcard $(SRC)/*.h) $(CPU)
	mkdir -p $(OUT)
	clang++ -O2 -std=c++17 -Isrc -Iraylib-5.5_linux_amd64/include $< $(CPU) -o $@
$(OUT)/probe_policy: $(SRC)/probe_policy.cpp $(wildcard $(SRC)/*.h) $(OUT)/policy.o $(CPU)
	mkdir -p $(OUT)
	clang++ -O3 -std=c++17 -Isrc -Iraylib-5.5_linux_amd64/include $< $(OUT)/policy.o $(CPU) -o $@
$(OUT)/test_game_rom: $(SRC)/test_game_rom.cpp $(wildcard $(SRC)/*.h) $(CPU) build/retro/libquicknes.a
	mkdir -p $(OUT)
	clang++ -O2 -std=c++17 -Isrc -Iraylib-5.5_linux_amd64/include -Iocean/retro/nes_emu $< $(CPU) build/retro/libquicknes.a raylib-5.5_linux_amd64/lib/libraylib.a -Wl,--allow-shlib-undefined -lGL -lm -ldl -lpthread -lz -fopenmp -o $@
$(OUT)/test_teacher_sim: $(SRC)/test_teacher_sim.cpp $(wildcard $(SRC)/*.h) ocean/retro/curriculum_teacher.h $(CPU)
	mkdir -p $(OUT)
	clang++ -O2 -std=c++17 -Isrc -Iraylib-5.5_linux_amd64/include $< $(CPU) -o $@
$(OUT)/test_pool_sim: $(SRC)/test_pool_sim.cpp $(wildcard $(SRC)/*.h) ocean/retro/curriculum_teacher.h $(CPU)
	mkdir -p $(OUT)
	clang++ -O2 -std=c++17 -Isrc -Iraylib-5.5_linux_amd64/include $< $(CPU) -o $@
.PHONY: game-test teacher-test pool-test
teacher-test: $(OUT)/test_teacher_sim
	$(OUT)/test_teacher_sim
pool-test: $(OUT)/test_pool_sim
	$(OUT)/test_pool_sim
game-test: $(OUT)/test_modes $(OUT)/test_game_rom $(OUT)/test_teacher_sim
	$(OUT)/test_modes
	$(OUT)/test_game_rom
	$(OUT)/test_teacher_sim

$(OUT)/test_progress: $(SRC)/test_progress.cpp $(SRC)/game.h
	mkdir -p $(OUT)
	clang++ -O2 -std=c++17 $< -o $@
$(OUT)/test_progress_cuda: $(SRC)/test_progress.cpp $(SRC)/game.h
	mkdir -p $(OUT)
	$(NVCC) -O2 -arch=$(CUDA_ARCH) -std=c++17 -x cu $< -o $@
.PHONY: progress-test
progress-test: $(OUT)/test_progress $(OUT)/test_progress_cuda
	$(OUT)/test_progress
	$(OUT)/test_progress_cuda
