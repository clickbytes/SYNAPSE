@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
nvcc -O3 -arch=sm_86 benchmarks/device.cu -lcublas -o ../device.exe || exit /b 1
cl /EHsc /std:c++17 /O2 /I../synapse/llama-cpp-source/include /I../synapse/llama-cpp-source/ggml/include benchmarks/matched.cpp /Fo../matched.obj /Fe../lm/bin/matched.exe /link /LIBPATH:../lm/src llama.lib
