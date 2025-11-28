@echo off
echo ============================================
echo SVHN Digit Classifier Training
echo ============================================
echo.

REM Activate virtual environment if exists
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
)

REM Check if data exists
if not exist "data\raw\train_32x32.mat" (
    echo Data not found! Downloading...
    python scripts\download_data.py --data-dir data/raw
    echo.
)

REM Run training
echo Starting training...
python scripts\train_classifier.py ^
    --data-dir data/raw ^
    --model resnet18 ^
    --epochs 30 ^
    --batch-size 128 ^
    --lr 0.001 ^
    --aug-level medium ^
    --device cuda ^
    --amp

echo.
echo ============================================
echo Training complete!
echo ============================================
pause
