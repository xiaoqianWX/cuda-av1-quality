@echo off
setlocal
cd /d "%~dp0"
set "VS=%ProgramFiles%\Microsoft Visual Studio\2022\Community"
if not exist "%VS%\Common7\Tools\VsDevCmd.bat" for /f "usebackq tokens=*" %%v in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%v"
if not exist "%VS%\Common7\Tools\VsDevCmd.bat" (
    echo Visual Studio 2022 with Desktop development using C++ is required.
    exit /b 2
)
call "%VS%\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 || exit /b 1
if not defined CUDA_PATH (
    echo Set CUDA_PATH to the local NVIDIA CUDA Toolkit directory.
    exit /b 2
)
set "PATH=%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%CUDA_PATH%\bin;%CUDA_PATH%\bin\x64;%PATH%"
set "prefix=%cd%\deps\prefix"
set "src=."
set "dest=build"
set "target=av1gpu-video"
if /i "%~1"=="libs" set "target=av1gpu_encoder"
if /i "%~1"=="motion" set "target=check-motion"
if /i "%~1"=="dependency" set "target=check-dependency"
if /i "%~1"=="tests" set "target=av1gpu-video check-motion check-dependency"
if not exist "%src%\CMakeLists.txt" (
    echo Run build-windows.cmd from a complete source checkout.
    exit /b 2
)
if not exist deps mkdir deps || exit /b 1
if not exist build mkdir build
if not exist "%prefix%\lib\jpeg-static.lib" goto depsneeded
if not exist "%prefix%\lib\zlibstatic.lib" goto depsneeded
if not exist "%prefix%\lib\libpng16_static.lib" goto depsneeded
if not exist "%prefix%\lib\libwebp.lib" goto depsneeded
goto build
:depsneeded
call :lib zlib madler/zlib v1.3.1 "-DZLIB_BUILD_EXAMPLES=OFF" 17e88863f3600672ab49182f217281b6fc4d3c762bde361935e436a95214d05c zlibstatic || exit /b 1
call :lib jpeg libjpeg-turbo/libjpeg-turbo 3.1.2 "-DWITH_SIMD=OFF -DENABLE_SHARED=OFF -DWITH_TOOLS=OFF -DWITH_TESTS=OFF" 560f6338b547544c4f9721b18d8b87685d433ec78b3c644c70d77adad22c55e6 jpeg-static || exit /b 1
call :lib png pnggroup/libpng v1.6.50 "-DPNG_SHARED=OFF -DPNG_TESTS=OFF -DPNG_TOOLS=OFF" 71158e53cfdf2877bc99bcab33641d78df3f48e6e0daad030afe9cb8c031aa46 libpng16_static || exit /b 1
call :lib webp webmproject/libwebp v1.5.0 "-DWEBP_BUILD_ANIM_UTILS=OFF -DWEBP_BUILD_CWEBP=OFF -DWEBP_BUILD_DWEBP=OFF -DWEBP_BUILD_GIF2WEBP=OFF -DWEBP_BUILD_IMG2WEBP=OFF -DWEBP_BUILD_VWEBP=OFF -DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_LIBWEBPMUX=OFF -DWEBP_BUILD_WEBPMUX=OFF -DWEBP_BUILD_EXTRAS=OFF" 668c9aba45565e24c27e17f7aaf7060a399f7f31dba6c97a044e1feacb930f37 libwebp || exit /b 1
:build
if /i "%~1"=="deps" exit /b 0
cmake -S "%src%" -B "%dest%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native "-DCMAKE_PREFIX_PATH=%prefix%" "-DJPEG_LIBRARY=%prefix%\lib\jpeg-static.lib" "-DZLIB_LIBRARY=%prefix%\lib\zlibstatic.lib" || exit /b 1
rem CUDA 12.0 lacks split compilation. Use it only when this compiler supports it.
nvcc.exe --help | findstr.exe /L /C:"--split-compile" >nul && set "NVCC_APPEND_FLAGS=%NVCC_APPEND_FLAGS% --split-compile=12"
cmake --build "%dest%" --config Release --target %target% -j 4 || exit /b 1
echo Built %target% in %dest%\third_party\av1gpu
exit /b 0

:lib
if exist "%prefix%\lib\%6.lib" exit /b 0
if not exist deps\%1 mkdir deps\%1
if not exist deps\%1\CMakeLists.txt (
    if not exist deps/%1.tgz (
        curl.exe -fsSL --retry 3 -o deps/%1.tgz https://codeload.github.com/%2/tar.gz/refs/tags/%3 || exit /b 1
    )
    powershell.exe -NoProfile -NonInteractive -Command "if ([BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash([IO.File]::ReadAllBytes('deps/%1.tgz'))).Replace('-','') -ne '%~5') { [Console]::Error.WriteLine('SHA256 check failed for %1.tgz'); exit 1 }" || exit /b 1
    tar.exe -xf deps/%1.tgz -C deps/%1 --strip-components 1 || exit /b 1
)
cmake -S deps/%1 -B deps/build-%1 -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_INSTALL_PREFIX=%prefix%" "-DCMAKE_PREFIX_PATH=%prefix%" -DCMAKE_POLICY_DEFAULT_CMP0091=NEW -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded -DBUILD_SHARED_LIBS=OFF %~4 || exit /b 1
cmake --build deps/build-%1 --target install -j 8 || exit /b 1
echo %3>deps\%1.ok
exit /b 0
