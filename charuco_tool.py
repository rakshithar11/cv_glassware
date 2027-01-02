"""Print the ChArUco board and calibrate the camera.

    python charuco_tool.py board                     -> charuco_board.pdf (A4, true size)
    python charuco_tool.py board -o board.png
    python charuco_tool.py calibrate <folder>        -> measurement/charuco_camera.json
"""

import argparse
import sys
from pathlib import Path

from measurement import charuco


def cmd_board(args):
    charuco.write_board(args.output)
    print(f"Saved {args.output} (A4 landscape).")
    print("Print at 100 % / actual size, then check that the line on the page measures 100.0 mm.")


def cmd_calibrate(args):
    cam = charuco.calibrate_folder(args.folder, args.output)
    for name, why in cam.skipped:
        print(f"  skipped {name}: {why}")
    w, h = cam.image_size
    print(f"Calibrated from {cam.n_views} photos ({w}x{h} px).")
    print(f"  reprojection error  {cam.rms_px:.3f} px RMS   (good: below 0.5)")
    print(f"  focal length        {cam.K[0, 0]:.1f} / {cam.K[1, 1]:.1f} px, uncertainty {cam.focal_std_pct:.2f} %")
    if cam.rms_px > 1.0:
        print("WARNING: high error. Is the board flat, printed at 100 % and sharp in every photo?")
    if cam.focal_std_pct > 0.5:
        print("WARNING: focal length is poorly determined. Add photos with the board tilted 30-45 deg "
              "in different directions.")
    print(f"Saved {args.output}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("board", help="write the printable board (PDF or PNG)")
    b.add_argument("-o", "--output", type=Path, default=Path("charuco_board.pdf"))
    b.set_defaults(run=cmd_board)
    c = sub.add_parser("calibrate", help="calibrate the camera from a folder of board photos")
    c.add_argument("folder", type=Path)
    c.add_argument("-o", "--output", type=Path, default=charuco.CAMERA_FILE)
    c.set_defaults(run=cmd_calibrate)
    args = ap.parse_args(argv)
    try:
        args.run(args)
    except charuco.CharucoError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
