# FootfallCam AI Engineer Assessment

This program lists staff presence by frame and exports the center of each staff person box. It uses pretrained YOLO26n, ByteTrack, and OpenCV matching against two badge crops derived from the assessment sample. The submitted sample run uses a corridor crop and one expected badge wearer.

## Windows setup

Use Python 3.11 and run these commands from the repository folder in PowerShell.

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The first run can download `yolo26n.pt` from Ultralytics. For an offline demo, save that model file in this folder in advance or pass its location with `--model`. Use the original video provided by FootfallCam as the input. The repository includes the two badge reference crops. Use the original assessment video supplied to you for the sample run.

## Reproduce the sample run

Replace `path-to` with the folder that contains the original video.

```powershell
& .\.venv\Scripts\python.exe .\staff_track.py "C:\path-to\sample(1).mp4" --output .\results --corridor 0.375 0.7916667 --corridor-views multi --single-staff --badge-bottom-view
```

For another camera, choose the corridor's left and right boundaries as fractions of image width. The bounds above are for the supplied sample. A default run with just the input and `--output` uses the full frame. Use `--single-staff` when one staff member is expected. Use `--badge-bottom-view` with a corridor if the viewpoint makes the badge appear upside down in the lower half.

## Output files

- `staff_frames.csv` has a row for each frame. Filter `result` to `staff_candidate` to answer the main task. `no_qualified_track` means the program found insufficient staff evidence in that frame.
- `staff_positions.csv` contains the staff positions. `staff_x_px` and `staff_y_px` are the bounding-box center in source-image pixels, with the origin at the top left. `position_source` indicates a tracked or interpolated location.
- `sample_outputs/` contains the CSVs and summary from the supplied clip plus the comparison against manual review. Frame numbering starts at 0. The clip contains 1,341 frames at 25 FPS.

The sample was also used to develop the method. In the manual review, the final configuration found 51 of 70 staff frames sampled from this clip. It raised no staff flag on the 43 frames where a reviewer did not see staff. The other 22 samples were uncertain and were excluded from these counts.
