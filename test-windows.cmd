@echo off
setlocal
cd /d "%~dp0"
set "bin=build\third_party\av1gpu"
set "video=%bin%\av1gpu-video.exe"
for %%f in (av1gpu-video check-motion check-dependency) do (
    if not exist "%bin%\%%f.exe" (
        echo Build the encoder and test targets first with build-windows.cmd tests
        exit /b 2
    )
)
for %%f in (python.exe ffmpeg.exe ffprobe.exe) do (
    where.exe %%f >nul || exit /b 2
)
set "PYTHONOPTIMIZE="
python.exe -X utf8 -c "import numpy" || exit /b 2
"%video%" --version || exit /b 1
"%bin%\check-motion.exe" || exit /b 1
"%bin%\check-dependency.exe" || exit /b 1
python.exe -X utf8 tests\check_quality.py "%video%" --dual || exit /b 1
python.exe -X utf8 tests\check_video.py "%video%" || exit /b 1
python.exe -X utf8 tests\check_color.py "%bin%\encode.py" || exit /b 1
python.exe -X utf8 tests\check_cli.py "%video%" || exit /b 1
python.exe -X utf8 tests\check_export.py "%video%" "%bin%\encode.py" || exit /b 1
python.exe -X utf8 tests\check_pframes.py "%video%" || exit /b 1
python.exe -X utf8 tests\check_inter.py "%video%" || exit /b 1
echo All video checks passed.
exit /b 0
