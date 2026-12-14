# Pictures (Qwen4 vision)

Send a photo to the phone's chat server the OpenAI way (an `image_url` part with a base64 JPEG or PNG) and the model
answers about it. Everything runs on the phone.

## How a picture goes through

1. `nordchat` decodes the picture, hashes it and starts `nordvis`, a short-lived helper.
2. `nordvis` runs Qwen4's vision tower (llama.cpp's mtmd, CPU only) on the phone's two big cores, writes the picture's
   embedding rows to `img/<hash>-<cap>.emb` and exits, so its ~0.6 GB is free again before the model reads the prompt.
   The same picture sent again is read from that file.
3. The prompt gets `<|vision_start|>`, one `<|image_pad|>` per embedding row and `<|vision_end|>`. The engine gets an
   `I <start> <nx> <ny> <key> <file>` line before `G` and places the rows there, with Qwen-VL M-RoPE positions
   (time, row, column) in the full-attention layers.

## Files on the phone

| File | Where | What |
|---|---|---|
| `mmproj-qwen4.gguf` | `/data/local/tmp/chat/` | The vision tower, 2D weights at Q8_0 (614 MB) |
| `vocab-qwen4.gguf` | `/data/local/tmp/chat/` | The model's metadata and vocabulary with no tensors, so `nordvis` loads in a second |
| `nordvis` | `/data/local/tmp/chat/` | The helper, built from `nordvis.cpp` |

All three are in the model pack and `phone/push.sh` puts them in place.

## Settings (`chat.sh` sets these)

| Variable | Default | What |
|---|---|---|
| `NORD_IMG_TOKENS` | 144 | Most tokens a picture may use. Fewer is faster, more keeps finer detail |
| `NORDVIS_CPUS` | 6-7 | Cores for the vision tower. The engine waits while it runs, so the big cores are free |
| `NORDVIS_THREADS` | 2 | One thread per core |

## Speed on the OnePlus Nord (Snapdragon 765G)

Encode time for one photo, measured on the phone with `bench-vis.sh`:

| Cores | Tokens | Encode |
|---|---|---|
| 4 little (0-3) | 256 | 79 s |
| 2 big (6-7) | 256 | 33 s |
| 2 big | 192 | 23 s |
| 2 big | 144 | 16.6 s |
| 2 big | 100 | 12.8 s |
| 3 (7,6,5) | 144 | 21.4 s |

At 144 tokens a whole photo answer took 32.6 s end to end (encode 19 s, prompt 8.9 s, answer at 10 tok/s). On the
phone it described a cat, a dahlia and the Apollo 11 New York Times front page (headline "MEN WALK ON MOON")
correctly, and a pagoda at 256 tokens.

## Building

The pack ships the files above. To build them yourself you need a llama.cpp checkout and the Android NDK.

```bash
# llama.cpp for Android, static, CPU with dot-product
cmake -S llama.cpp -B llama.cpp/build-android -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-29 -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16 -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF
cmake --build llama.cpp/build-android -j --target mtmd llama

# the helper
B=llama.cpp/build-android
$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android29-clang++ -O2 -std=c++17 \
  -march=armv8.2-a+dotprod+fp16 -Illama.cpp/include -Illama.cpp/ggml/include -Illama.cpp/tools/mtmd \
  nordvis.cpp -o nordvis -static-libstdc++ -Wl,--start-group $B/tools/mtmd/libmtmd.a $B/src/libllama.a \
  $(find $B -name libvendor-hash.a) $B/ggml/src/libggml.a $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml-base.a \
  -Wl,--end-group -ldl -lm

# the vision tower at Q8_0 and the vocab-only gguf
LLAMA_CPP=llama.cpp python3 qmmproj.py mmproj-Qwen4-35B-A3B-BF16.gguf mmproj-qwen4.gguf
LLAMA_CPP=llama.cpp python3 mkvocab.py MODEL.gguf vocab-qwen4.gguf   # any Qwen4-35B-A3B gguf
```

## Checking it

`python3 httptest.py http://<phone>:8080 photo.jpg "Describe this image in two sentences."` prints the answer and
the server's timings (`image_encode_ms`, `image_tokens`, prompt and answer speed).
