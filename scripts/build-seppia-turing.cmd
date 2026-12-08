@echo off
setlocal
cd /d "%~dp0\.."

rem --- Visual Studio environment -------------------------------------------------
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" (
  for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
)
if defined VSDIR if exist "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat"

rem --- CMake / Ninja shipped with Visual Studio -----------------------------------
if defined VSDIR (
  if exist "%VSDIR%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin" set "PATH=%VSDIR%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%PATH%"
  if exist "%VSDIR%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja" set "PATH=%VSDIR%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"
)
where cmake >nul 2>&1 || (echo [error] cmake not found. Install CMake 3.28+ or use the VS Build Tools copy. & exit /b 1)

rem --- CUDA ----------------------------------------------------------------------
if not defined CUDA_PATH (
  if exist "%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v13.4" set "CUDA_PATH=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v13.4"
)
if not defined CUDA_PATH (
  echo [error] CUDA_PATH is not set and the default CUDA 13.4 path was not found.
  echo         Run: set CUDA_PATH=C:\path\to\cuda
  exit /b 1
)
set "PATH=%CUDA_PATH%\bin;%CUDA_PATH%\bin\x64;%PATH%"

rem --- Configure ----------------------------------------------------------------
if not exist "build\sm75\build.ninja" (
  cmake -S . -B build\sm75 -G Ninja ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DSEPPIA_ENABLE_CUDA=ON ^
    -DSEPPIA_BUILD_TESTS=OFF ^
    -DSEPPIA_BUILD_CLI=ON ^
    -DCMAKE_CUDA_ARCHITECTURES=75 ^
    -DCUDAToolkit_ROOT="%CUDA_PATH%" || exit /b 1
)

rem --- Build --------------------------------------------------------------------
rem Cap parallelism: ptxas can hit transient parser/resource failures when a dozen
rem heavy CUDA translation units compile at once on a high-core Windows box.
if not defined SEPPIA_JOBS set "SEPPIA_JOBS=%NUMBER_OF_PROCESSORS%"
if %SEPPIA_JOBS% GTR 8 set "SEPPIA_JOBS=8"
cmake --build build\sm75 -j %SEPPIA_JOBS% -- -k 0 || exit /b 1

echo.
echo Built build\sm75\seppia.exe
