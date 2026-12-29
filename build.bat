@echo off
cd /d "%~dp0"
py -3.11 -m venv venv || goto :err
call venv\Scripts\activate.bat
python -m pip install --upgrade pip || goto :err
rem CPU. For NVIDIA GPU replace /cpu with /cu121
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu || goto :err
pip install -r requirements.txt || goto :err
if exist dist\GenderSub\thay_the.txt copy /y dist\GenderSub\thay_the.txt thay_the.txt
if exist dist\GenderSub\models move dist\GenderSub\models models_backup
if not exist fonts mkdir fonts
curl -g -L -f -o fonts\Inter.ttf "https://github.com/google/fonts/raw/main/ofl/inter/Inter%%5Bopsz%%2Cwght%%5D.ttf"
pyinstaller --noconfirm --clean --onedir --windowed --name GenderSub ^
 --hidden-import PIL._tkinter_finder --add-data "fonts;fonts" --collect-all customtkinter --collect-all transformers --collect-all imageio_ffmpeg ^
 --copy-metadata tqdm --copy-metadata regex --copy-metadata requests ^
 --copy-metadata packaging --copy-metadata filelock --copy-metadata numpy ^
 --copy-metadata tokenizers --copy-metadata huggingface-hub ^
 --copy-metadata safetensors --copy-metadata pyyaml app.py || goto :err
if exist models_backup move models_backup dist\GenderSub\models
if not exist dist\GenderSub\thay_the.txt copy thay_the.txt dist\GenderSub\
echo DONE: dist\GenderSub\GenderSub.exe
pause
exit /b 0
:err
echo BUILD FAILED - see the message above
pause
exit /b 1
