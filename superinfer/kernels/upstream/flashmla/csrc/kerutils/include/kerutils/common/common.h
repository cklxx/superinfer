// Copied from deepseek-ai/FlashMLA@ba89a3466e9470ad08ab39738d4e7bb66989e1e7 (MIT) and adapted; see NOTICE
#pragma once

namespace kerutils {}

#define KU_PRINTLN(fmt, ...) { cute::print(fmt, ##__VA_ARGS__); print("\n"); }

namespace ku = kerutils;

