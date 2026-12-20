@echo off
rem Build for this machine only: MSVC Arm64 + CUDA 13.5 Arm64, Ninja, Release.
rem
rem usage: build.cmd <build name> [components] [target ...]
rem   build name   a folder under build\. Use your own name so builds running at the same time do not collide.
rem   components   "all" (default) or component folders joined with +, for example src/text+tests/text
rem   target       Ninja targets; none builds everything that was configured
rem Binaries land in build\<build name>\bin.
setlocal
if "%~1"=="" (
    echo usage: build.cmd ^<build name^> [components^|all] [target ...]
    exit /b 2
)
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvarsarm64.bat" >nul || exit /b 1
rem CUDA 13.5: a copy in %USERPROFILE%\cuda-13.5 if there is one, else the toolkit NVIDIA's installer set up
set "CUDA_DIR=%USERPROFILE%\cuda-13.5"
if not exist "%CUDA_DIR%\bin\nvcc.exe" set "CUDA_DIR=%CUDA_PATH_V13_5%"
if not exist "%CUDA_DIR%\bin\nvcc.exe" (
    echo CUDA 13.5 not found: install the CUDA Toolkit 13.5 for Windows on Arm, or unpack it to %%USERPROFILE%%\cuda-13.5
    exit /b 1
)
set "CUDA_PATH=%CUDA_DIR%"
set "CUDAToolkit_ROOT=%CUDA_DIR%"
set "CUDACXX=%CUDA_DIR%\bin\nvcc.exe"
set "PATH=%CUDA_DIR%\bin;%PATH%"
set "ROOT=%~dp0"
set "B=%ROOT%build\%~1"
set "COMP=%~2"
if "%COMP%"=="" set "COMP=all"
set "TARGETS="
:next
if "%~3"=="" goto run
set "TARGETS=%TARGETS% %~3"
shift /3
goto next
:run
if not exist "%B%\tmp" mkdir "%B%\tmp"
set "TEMP=%B%\tmp"
set "TMP=%B%\tmp"
rem NIBBLER_CMAKE_ARGS: more cmake options, e.g. -DNIBBLER_RELEASE=ON (tools\release\build-release.ps1)
cmake -S "%ROOT%." -B "%B%" -G Ninja -DCMAKE_BUILD_TYPE=Release "-DFP4_COMPONENTS=%COMP%" %NIBBLER_CMAKE_ARGS% >"%B%\configure.log" 2>&1
if errorlevel 1 (
    type "%B%\configure.log"
    exit /b 1
)
if defined TARGETS (cmake --build "%B%" --target %TARGETS%) else (cmake --build "%B%")
exit /b %ERRORLEVEL%
