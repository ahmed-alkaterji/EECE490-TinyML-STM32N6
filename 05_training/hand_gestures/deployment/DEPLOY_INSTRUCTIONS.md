# Deploying the gesture model to the STM32N6570-DK

`deploy_gestures.ps1` does everything in one command: it adds the gesture print to ST's board application, writes the config with the right paths, and runs ST's deployment (ST Edge AI Core converts the model to C code and NPU instructions, STM32CubeIDE builds it, STM32CubeProgrammer flashes it).

> **No spaces in any path.** ST warns that spaces break the build. Keep everything under `C:\st_ai\`, not under `Documents\AUB\FALL 3\...`.

## 1. Install (once)

1. **STM32CubeIDE** (1.17 or newer) and **ST Edge AI Core 4.0** to their default `C:\ST\...` folders. **STM32CubeProgrammer** (default folder) for fast model switching.
2. **Python 3.12** from python.org, with "Add python.exe to PATH" ticked, and **Git**.
3. In PowerShell:
   ```
   mkdir C:\st_ai
   cd C:\st_ai
   git clone --depth 1 https://github.com/STMicroelectronics/stm32ai-modelzoo-services.git
   cd stm32ai-modelzoo-services
   git submodule update --init application_code/object_detection/STM32N6
   python -m venv st_zoo
   st_zoo\Scripts\activate
   pip install -r requirements.txt
   ```
   If the clone fails with "Filename too long": `git config --global core.longpaths true`, then clone again.
4. Unzip `EECE490_gesture_demo.zip` to `C:\st_ai\EECE490_gesture_demo`.

## 2. Flash the board

1. Camera ribbon cable connected.
2. **Both BOOT switches to the RIGHT** (development mode).
3. **STLINK USB-C port** to the PC with a **USB-C to USB-C cable** (USB-A cables may not supply enough power). Unplug and replug the board.
4. In PowerShell:
   ```
   cd C:\st_ai\EECE490_gesture_demo\deployment
   powershell -ExecutionPolicy Bypass -File deploy_gestures.ps1
   ```
   It finds ST Edge AI Core and CubeIDE under `C:\ST\` by itself; if not, add `-StEdgeAI <path to stedgeai.exe> -CubeIDE <path to stm32cubeide.exe>`. Add `-DryRun` first to see what it will do. The real run takes a few minutes and should end with **DONE**.
5. **Both BOOT switches to the LEFT** (boot from flash), then unplug and replug the board. The app now starts on every power-up.
6. Optional, for switching models in about a minute during the demo: `powershell -ExecutionPolicy Bypass -File save_build.ps1 -Name gestures` (see `README_DEMO.md`).

## 3. Test

- Stand about 1 m from the camera (the training images show people at 0.5–4 m).
- Show each gesture: like, dislike, palm, fist, peace, ok. The LCD shows the box, the label, the confidence and the inference time in ms: write the inference time down for the report.
- Too many wrong boxes: raise `confidence_thresh` to 0.6 in `deployment_n6_gestures.yaml` and deploy again. Gestures missed: lower it to 0.4.

## If something fails

Copy the last ~30 lines of the PowerShell output. Common causes:

- a wrong tool path, or a space in a path
- the board not in development mode while flashing
- a USB-A cable
- `application_code\object_detection\STM32N6` empty: run the `git submodule` line again

`apply_firmware_patch.py` changes only ST's `main.c` (its original is kept as `main.c.orig`). If it cannot find its insertion point in a different ST version, add the snippet by hand: `laptop_control/firmware_snippet.md`.
