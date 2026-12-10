"""Add the gesture print (for laptop music control) to ST's STM32N6 object-detection app.

Inserts a small block into Display_NetworkOutput() in main.c so that every camera frame
prints one line over the ST-LINK USB serial port:  "GES <gesture> <confidence %>".
Safe to run several times: it does nothing if the patch is already there.

Usage:
    python apply_firmware_patch.py <path to stm32ai-modelzoo-services>
    python apply_firmware_patch.py --main-c <path to main.c>
"""

import argparse
import shutil
import sys
from pathlib import Path

MARKER = "EECE490_GESTURE_PRINT"
CR, LF = chr(13), chr(10)

SNIPPET = """\
  /* EECE490_GESTURE_PRINT: send the most confident gesture of this frame to the laptop. */
  {
    int32_t best = -1;
    for (int32_t i = 0; i < nb_rois; i++)
    {
      /* Skip relaxed hands, keep the most confident real gesture */
      if (strcmp(classes_table[rois[i].class_index], "no_gesture") == 0) continue;
      if (best < 0 || rois[i].conf > rois[best].conf) best = i;
    }
    if (best >= 0)
      printf("GES %s %d\\n", classes_table[rois[best].class_index], (int)(rois[best].conf * 100.0f));
    else
      printf("GES none 0\\n");
  }

"""

MAIN_C = Path("application_code/object_detection/STM32N6/Application/STM32N6570-DK/Src/main.c")


def patch(text: str) -> str:
    """Return main.c text with the snippet inserted (text uses LF line endings)."""
    if MARKER in text:
        return text
    if "#include <string.h>" not in text:
        text = text.replace("#include <stdio.h>", "#include <stdio.h>" + LF + "#include <string.h>", 1)
    start = text.find("static void Display_NetworkOutput(")
    if start < 0:
        raise ValueError("Display_NetworkOutput() not found")
    # Skip the prototype (ends with ';' before any '{') and use the definition
    body = text.find("{", text.find(")", start))
    proto_end = text.find(";", start)
    if proto_end != -1 and proto_end < body:
        start = text.find("static void Display_NetworkOutput(", proto_end)
        if start < 0:
            raise ValueError("definition of Display_NetworkOutput() not found")
        body = text.find("{", text.find(")", start))
    anchor = text.find("UTIL_LCD_SetBackColor(0x40000000);", body)
    if anchor < 0:
        raise ValueError("insertion point (UTIL_LCD_SetBackColor(0x40000000);) not found")
    for needed in ("rois", "nb_rois", "classes_table"):
        if needed not in text[body:anchor]:
            raise ValueError(f"'{needed}' not used in Display_NetworkOutput(): app version differs")
    line_start = text.rfind(LF, 0, anchor) + 1
    return text[:line_start] + SNIPPET + text[line_start:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zoo", nargs="?", help="path to stm32ai-modelzoo-services")
    ap.add_argument("--main-c", help="path to main.c (instead of the model-zoo path)")
    args = ap.parse_args()
    if args.main_c:
        path = Path(args.main_c)
    elif args.zoo:
        path = Path(args.zoo) / MAIN_C
    else:
        ap.error("give the model-zoo path or --main-c")
    if not path.is_file():
        sys.exit(f"main.c not found: {path}\nRun 'git submodule update --init application_code/object_detection/STM32N6' "
                 "in the model-zoo folder first.")

    raw = path.read_bytes().decode("utf-8", errors="surrogateescape")
    if MARKER in raw:
        print(f"Already patched: {path}")
        return
    crlf = (CR + LF) in raw
    try:
        new = patch(raw.replace(CR + LF, LF))
    except ValueError as e:
        sys.exit(f"Could not patch {path}: {e}\nAdd the snippet by hand (laptop_control/firmware_snippet.md).")
    if crlf:  # keep the file's Windows line endings
        new = new.replace(LF, CR + LF)
    backup = path.with_suffix(".c.orig")
    if not backup.exists():
        shutil.copy2(path, backup)
    path.write_bytes(new.encode("utf-8", errors="surrogateescape"))
    print(f"Patched {path}\n(original saved as {backup.name})")


if __name__ == "__main__":
    main()
