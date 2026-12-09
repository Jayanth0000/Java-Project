@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if defined JAVA_HOME (
  set "JAVAC=%JAVA_HOME%\bin\javac.exe"
  set "JAVA=%JAVA_HOME%\bin\java.exe"
) else (
  set "JAVAC=javac"
  set "JAVA=java"
)
if not exist "out" mkdir "out"
if not exist "out" exit /b 1
"%JAVAC%" -encoding UTF-8 --release 17 -d "out" src\*.java tests\*.java
if errorlevel 1 (
  echo Compilation failed.
  exit /b 1
)
"%JAVA%" -cp "out" ClassifierSelfTest
exit /b %ERRORLEVEL%
