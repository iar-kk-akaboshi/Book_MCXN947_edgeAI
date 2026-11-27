/* NXP 音声認識ライブラリ VIT (Voice Intelligent Technology) のテストプログラム
 * - 起動語 (Wake Word)   : 「ASADA」のような機器に呼びかける合図
 * - 音声コマンド         : 起動語のあとに話す「MUTE」などの命令
 * - フレーム            : 音声を 30ms ごとに区切った単位 (480 サンプル@16kHz)
 * - サンプル            : 音声の 1 点分の値 (16bit 整数)
 * SDK を使わず、起動時の初期設定を自前で実装している */

#include <stdint.h> 
#include <stdio.h>  
#include <stddef.h> 

#define REG32(addr) (*(volatile uint32_t *)(addr))

/* Cortex-M33 CPU 内部のレジスタ */
#define SCB_CPACR REG32(0xE000ED88u)
#define SCB_NSACR REG32(0xE000ED8Cu)

/* MCXN947 固有のレジスタ (SYSCON: クロックとリセット管理) */
#define SYSCON_BASE 0x40000000u
#define SYSCON_AHBCLKCTRLSET2 REG32(SYSCON_BASE + 0x228u)
#define SYSCON_ECC_ENABLE_CTRL REG32(SYSCON_BASE + 0xE44u)

/* PowerQuad: 信号処理 (FFT など) を高速化する専用ハードウェア */
#define POWERQUAD_EVENTEN REG32(0x400BF000u + 0x194u)
#define POWERQUAD_BIT (1u << 19)

void RESET_PeripheralReset(uint32_t peripheral) {
	const uint32_t reg = peripheral >> 16;
	const uint32_t mask = 1u << (peripheral & 0xFFFFu);
	if (reg >= 4u) return;
	REG32(SYSCON_BASE + 0x120u + 4u * reg) = mask;
	while ((REG32(SYSCON_BASE + 0x100u + 4u * reg) & mask) == 0u);
	REG32(SYSCON_BASE + 0x140u + 4u * reg) = mask;
	while ((REG32(SYSCON_BASE + 0x100u + 4u * reg) & mask) != 0u);
}

int __low_level_init(void) {
	SCB_CPACR |= (3u << 20) | (3u << 22) | (3u << 0) | (3u << 2);
	SCB_NSACR |= (3u << 0) | (3u << 10);
	SYSCON_ECC_ENABLE_CTRL = 0;
	SYSCON_AHBCLKCTRLSET2 = POWERQUAD_BIT;
	RESET_PeripheralReset((2u << 16) | 19u);
	POWERQUAD_EVENTEN = 0x1u | 0x2u | 0x4u | 0x8u | 0x10u | 0x80u;
	return 1;
}

#include "PL_platformTypes_CortexM.h"      /* VIT が使う型 (PL_INT16 など) の定義 */
#include "VIT.h"                           /* VIT ライブラリの関数・構造体の宣言 */
#include "VIT_package\VIT_Model_ja.h"      /* 日本語の認識モデル (起動語・コマンドの学習データ) */
/* 以下は録音済みのテスト音声 (16kHz, 16bit の PCM を C の配列にしたもの) */
#include "test_audio_ja_asada1.h"          /* 起動語「ASADA」(録音 1) */
#include "test_audio_ja_mute.h"            /* コマンド「MUTE」 */

#define VIT_ARENA_SIZE (288u * 1024u)
#define VIT_TEMP_SIZE (64u * 1024u)
#define VIT_ALIGNMENT 8u
#define VIT_SILENCE_SAMPLES (34u * VIT_SAMPLES_PER_30MS_FRAME)
#define WAKE_END_SAMPLE (VIT_SAMPLE_RATE * 2u)
#define GAP_SAMPLES (VIT_SAMPLE_RATE / 5u)
#define COMMAND_START_SAMPLE (VIT_SAMPLE_RATE * 3u / 5u)
#define VIT_TRAILING_SAMPLES (6u * VIT_SAMPLE_RATE)
#define SAMPLE_COUNT(samples) (sizeof(samples) / sizeof((samples)[0]))

static uint64_t vit_arena[VIT_ARENA_SIZE / sizeof(uint64_t)];
#pragma data_alignment = 8
static uint64_t vit_temporary[VIT_TEMP_SIZE / sizeof(uint64_t)] @"VIT_TEMP";
static PL_INT16 input_frame[VIT_SAMPLES_PER_30MS_FRAME];

static int run_vit(void) {
	VIT_InstanceParams_st params = {VIT_SAMPLE_RATE, _1CHAN, VIT_SAMPLES_PER_30MS_FRAME,
									VIT_MCXN94X, VIT_API_VERSION};
	VIT_ControlParams_st control = {(VIT_OperatingMode_en)(VIT_WAKEWORD_ENABLE | VIT_VOICECMD_ENABLE),
									-81.0f, 6.0f, 5.0f, PL_FALSE, PL_FALSE, 0};
	PL_MemoryTable_st memory;
	VIT_Handle_t handle = PL_NULL;
	VIT_ReturnStatus_en status;
	VIT_ModelInfo_st model_info;
	VIT_LibInfo_st lib_info;
	size_t used = 0, i;
	const unsigned expected_wake_id = 2;
	const unsigned expected_command_id = 1;
	size_t audio_samples;
	unsigned wake_count = 0, command_count_found = 0;
	unsigned expected_wake_found = 0, expected_command_found = 0;
#define CHECK_VIT(call) do { status = (call); if (status != VIT_SUCCESS) { printf(#call " failed: %d\r\n", (int)status); return -1; } } while (0)

	/* Get lib and model info */
	CHECK_VIT(VIT_GetLibInfo(&lib_info));
	printf("VIT library release: 0x%x\r\n", (unsigned)lib_info.VIT_LIB_Release);
	CHECK_VIT(VIT_SetModel(VIT_Model_ja, VIT_MODEL_IN_SLOW_MEM));
	CHECK_VIT(VIT_GetModelInfo(&model_info));
	printf("VIT model release: 0x%x\r\n", (unsigned)model_info.VIT_Model_Release);
	printf("VIT model: language=%s, wake words=%u, voice commands=%u\r\n",
		   model_info.pLanguage != PL_NULL ? model_info.pLanguage : "(not provided)",
		   (unsigned)model_info.NbOfWakeWords, (unsigned)model_info.NbOfVoiceCmds);

	/* Get memory table and allocate */
	CHECK_VIT(VIT_GetMemoryTable(PL_NULL, &memory, &params));
	for (i = 0; i < PL_NR_MEMORY_REGIONS; ++i)
		printf("VIT memory region %u: %u bytes\r\n", (unsigned)i, (unsigned)memory.Region[i].Size);

	for (i = 0; i < PL_NR_MEMORY_REGIONS; ++i) {
		size_t size = memory.Region[i].Size;
		if (i == PL_MEMREGION_TEMPORARY) {
			if (size > sizeof(vit_temporary)) {
				printf("VIT temporary memory too small: %u bytes available\r\n",
					   (unsigned)sizeof(vit_temporary));
				return -1;
			}
			memory.Region[i].pBaseAddress = size ? vit_temporary : PL_NULL;
			continue;
		}
		if (size > VIT_ARENA_SIZE - used) {
			printf("VIT memory arena too small: %u bytes available for region %u\r\n",
				   (unsigned)(VIT_ARENA_SIZE - used), (unsigned)i);
			return -1;
		}
		memory.Region[i].pBaseAddress = size ? (unsigned char *)vit_arena + used : PL_NULL;
		used += (size + VIT_ALIGNMENT - 1u) & ~(VIT_ALIGNMENT - 1u);
	}

	/* Create VIT instance */
	CHECK_VIT(VIT_GetInstanceHandle(&handle, &memory, &params));

	/* Test ASADA1 + MUTE */
	if (WAKE_END_SAMPLE > SAMPLE_COUNT(test_audio_ja_asada1) ||
		COMMAND_START_SAMPLE > SAMPLE_COUNT(test_audio_ja_mute)) {
		printf("Recording too short for configured splice\r\n");
		return -1;
	}
	audio_samples = WAKE_END_SAMPLE + GAP_SAMPLES +
					SAMPLE_COUNT(test_audio_ja_mute) - COMMAND_START_SAMPLE;
	CHECK_VIT(VIT_SetControlParameters(handle, &control));
	printf("\r\n--- Test 1/1 ---\r\n");
	printf("Input: ASADA1 + MUTE, gap 0.2s\r\n");
	printf("Expected: wake word ID=%u, voice command ID=%u (MUTE)\r\n",
		   expected_wake_id, expected_command_id);
	printf("Voice command window: 5 seconds after wake detection\r\n");
	for (i = 0; i < VIT_SILENCE_SAMPLES + audio_samples + VIT_TRAILING_SAMPLES;
		 i += VIT_SAMPLES_PER_30MS_FRAME) {
		VIT_DetectionStatus_en result;
		size_t j;
		for (j = 0; j < VIT_SAMPLES_PER_30MS_FRAME; ++j) {
			size_t position = i + j;
			PL_INT16 sample = 0;
			if (position >= VIT_SILENCE_SAMPLES) {
				size_t offset = position - VIT_SILENCE_SAMPLES;
				if (offset < WAKE_END_SAMPLE) {
					sample = test_audio_ja_asada1[offset];
				} else if (offset >= WAKE_END_SAMPLE + GAP_SAMPLES && offset < audio_samples) {
					sample = test_audio_ja_mute[COMMAND_START_SAMPLE + offset -
											   WAKE_END_SAMPLE - GAP_SAMPLES];
				}
			}
			input_frame[j] = sample;
		}
		CHECK_VIT(VIT_Process(handle, input_frame, input_frame, &result));
		if (result == VIT_WW_DETECTED) {
			VIT_WakeWord_st word;
			CHECK_VIT(VIT_GetWakeWordFound(handle, &word));
			printf("Wake word detected: ID=%u, frame=%u\r\n", (unsigned)word.Id,
				   (unsigned)(i / VIT_SAMPLES_PER_30MS_FRAME));
			++wake_count;
			if (word.Id == expected_wake_id)
				expected_wake_found = 1;
		} else if (result == VIT_VC_DETECTED) {
			VIT_VoiceCommand_st command;
			CHECK_VIT(VIT_GetVoiceCommandFound(handle, &command));
			printf("Voice command detected: ID=%u, frame=%u%s\r\n", (unsigned)command.Id,
				   (unsigned)(i / VIT_SAMPLES_PER_30MS_FRAME),
				   command.Id == 0 ? " (UNKNOWN)" : "");
			if (command.Id != 0)
				++command_count_found;
			if (command.Id == expected_command_id)
				expected_command_found = 1;
		}
	}

	printf("Expected wake word: %s\r\n", expected_wake_found ? "DETECTED" : "NOT DETECTED");
	printf("Expected voice command: %s\r\n", expected_command_found ? "DETECTED" : "NOT DETECTED");
	printf("Total detections: wake=%u, known commands=%u\r\n", wake_count, command_count_found);
	printf("\r\nTest summary: %u/1 passed\r\n", expected_wake_found && expected_command_found ? 1u : 0u);
	return expected_wake_found && expected_command_found ? 0 : -1;
}

int main(void) {
	printf("Starting VIT Japanese wake-word and voice-command test\r\n");
	if (run_vit() != 0)
		printf("VIT test failed\r\n");
	while (1);
}
