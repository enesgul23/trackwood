# TrackWood

Detection, tracking and counting of floating wood in flume videos.
Code and data of the article *Piece-Scale Video Tracking of Floating Wood Transport and Trapping at an Open Spur Dike*
by Gul, E., Dursun, Ö. F., & Cici, İ.

`trackwood.zip` holds everything except the videos. Unpack `videos.zip` into `trackwood/videos/`.
Both files are at Figshare (https://doi.org/10.6084/m9.figshare.35464060); GitHub holds the code and the figure data only.

    python -m pip install -r requirements.txt        (Python 3.11)

## Track a video

    python track.py videos/1060.MP4

The annotated video, with the running counts at the inlet line L1 and the outlet line L2, and the tracks (CSV) are written
to `output/`. The settings are those of the paper.

    python track.py                                       all videos
    python track.py videos/1060.MP4 --detector yolo11m    second detector
    python track.py videos/1060.MP4 --frames 600          first frames only

A GPU is used if available. Detection takes about 0.04 s per frame on an RTX 4090 and about 1 s on a CPU.

## Draw a figure

    python figures/Fig1_code.py

draws `figures/Fig1.png` from `figures/Fig1_data/`. Figures 2 to 6 work the same way. The data files are named after the
panels (a, b, ...) that use them.

## Content

- `track.py`: detection, Kalman/IoU tracking and counting
- `weights/`: trained weights of RF-DETR (primary detector) and YOLO11m
- `videos/`: the 16 runs, named after the number of pieces and the discharge (`8060.MP4`: 80 pieces, 60 L/s);
  3840 × 2160 px, 119.88 fps. The detectors were trained on frames of run 20040.
- `figures/`: code and data of Figures 1 to 6

License: code MIT, videos and figure data CC BY 4.0, RF-DETR weights Apache-2.0, YOLO11m weights AGPL-3.0.
