@echo off
rem Builds native\build\veyra_cam_nr.dll with MSVC (Visual Studio 2022 or its Build Tools, x64 C++ tools).
rem Optional: set WINSDK_NUGET to a folder with the extracted Microsoft.Windows.SDK.CPP and
rem Microsoft.Windows.SDK.CPP.x64 NuGet packages when no Windows SDK is installed.
setlocal
set "HERE=%~dp0"
set "SDKV=10.0.26100.0"
set "DLSS_SDK_COMMIT=9981c6350dc58c0ce21f024fd65e31e851c31689"

for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%i"
if not defined VSROOT (echo Visual Studio x64 C++ tools not found & exit /b 1)
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if defined WINSDK_NUGET call :use_nuget_sdk
where cl >nul 2>&1 || (echo cl.exe not found & exit /b 1)

if not exist "%HERE%third_party\dlss-sdk\include\nvsdk_ngx.h" call :fetch_dlss_sdk || exit /b 1

cmake -S "%HERE%." -B "%HERE%build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl -DCMAKE_RC_COMPILER=rc -DCMAKE_MT=mt || exit /b 1
cmake --build "%HERE%build" || exit /b 1
exit /b 0

:use_nuget_sdk
set "SDK=%WINSDK_NUGET%\microsoft.windows.sdk.cpp\c"
set "SDKLIB=%WINSDK_NUGET%\microsoft.windows.sdk.cpp.x64\c"
set "INCLUDE=%INCLUDE%;%SDK%\Include\%SDKV%\ucrt;%SDK%\Include\%SDKV%\um;%SDK%\Include\%SDKV%\shared;%SDK%\Include\%SDKV%\winrt"
set "LIB=%LIB%;%SDKLIB%\ucrt\x64;%SDKLIB%\um\x64"
set "PATH=%SDK%\bin\%SDKV%\x64;%PATH%"
exit /b 0

:fetch_dlss_sdk
echo Fetching the NVIDIA DLSS SDK 310.9.16 headers and static NGX library...
git clone --filter=blob:none --no-checkout https://github.com/NVIDIA/DLSS.git "%HERE%third_party\dlss-sdk" || exit /b 1
git -C "%HERE%third_party\dlss-sdk" sparse-checkout set --no-cone /include/ /lib/Windows_x86_64/x64/ /LICENSE.txt || exit /b 1
git -C "%HERE%third_party\dlss-sdk" checkout %DLSS_SDK_COMMIT% || exit /b 1
exit /b 0
