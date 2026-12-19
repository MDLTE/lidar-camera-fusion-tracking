# LiDAR-camera fusion and multi-object tracking

[Versión en español](README.es.md)

Detects cars, pedestrians and cyclists in real driving data, measures how far away they
are with a LiDAR, and follows each one with a stable ID. C++17 core, ONNX Runtime on GPU,
ROS 2 Jazzy, evaluated on the KITTI tracking benchmark.

![Cars tracked on a road, camera and bird's-eye view](docs/media/cars.gif)

![Pedestrians tracked in a busy street](docs/media/pedestrians.gif)

*Top: camera, with class, ID and distance. Bottom: the same instant from above, with the
path of each object. Both clips are from sequences that were not used for tuning.*

## Results

On 11 test sequences (3 908 frames). The parameters were chosen only on the other 10, and
YOLO is the COCO model as published: it has never been trained on KITTI.

| Class | HOTA | MOTA | IDF1 | ID switches | Median distance error (0-20 / 20-40 / 40+ m) |
|---|---|---|---|---|---|
| Car | 71.4 | 80.7 | 88.3 | 21 | 0.36 / 0.34 / 0.42 m |
| Pedestrian | 49.2 | 45.3 | 68.8 | 74 | 0.06 / 0.09 / 0.16 m |
| Cyclist | 39.0 | 25.1 | 53.7 | 7 | 0.27 / 0.27 / 0.22 m |

It takes about 18 ms per frame on an RTX 4060 Laptop: 16.6 ms of detection, 1.9 ms of
fusion and 0.01 ms of tracking. Detection on the CPU (Ryzen 7 7435HS) takes 238 ms.

HOTA, MOTA and IDF1 come from [TrackEval](https://github.com/JonathonLuiten/TrackEval). It
has no cyclist class, so cyclists are scored with the pedestrian rules. These numbers are
from the training sequences, the only ones with public labels, so they are not comparable
with the KITTI leaderboard. Full tables: [test](docs/results/test.md),
[all sequences](docs/results/all.md).

### Does the LiDAR help the tracking?

Yes, mostly by keeping identities. Each row removes one part of the system:

| | Car HOTA | Car ID switches | Pedestrian HOTA | Pedestrian ID switches |
|---|---|---|---|---|
| Full system | **71.4** | **21** | **49.2** | **74** |
| Without ego-motion compensation | 71.1 | 23 | 47.9 | 87 |
| Matching by image box only | 68.5 | 91 | 45.4 | 147 |

Two people who cross in the image overlap in 2D, but they are meters apart in 3D. Cyclists
are the exception: they do not improve (39.0 against 39.4 HOTA), because their problem is
the detection. [Details](docs/results/ablation.md).

## How it works

```
image ──► YOLOv8m (ONNX Runtime, CUDA) ──► 2D boxes ─┐
                                                     ├─► 3D position ──► tracker ──► ID, distance, path
LiDAR ──► project to the image ──► remove the road ──┘                      ▲
GPS/IMU ──► pose of the camera ─────────────────────────────────────────────┘
```

1. **Projection.** A LiDAR point `X` lands on the pixel `P2 · R_rect · Tr_velo_cam · X`.

   ![LiDAR points over the image, colored by distance](docs/media/projection.png)
2. **Detection.** YOLO gives people, bicycles and cars. COCO has no cyclist, so a person
   aligned with a bicycle becomes one; bicycles without a rider are dropped.
3. **Fusion.** RANSAC finds the road and removes it. The remaining points of each box are
   split where there is a gap in depth, and the cluster that fills most of the box, at a
   depth that fits the size of the object, gives the distance. The LiDAR only sees the near
   side, so the center is pushed back: by a constant for people and bicycles, and for cars by
   an amount that depends on their visible width (a car seen from behind is narrow and deep;
   from the side, wide and shallow).
4. **Tracking.** A constant-velocity Kalman filter per object on the ground plane, in a
   fixed world frame: a parked car stays still although the camera moves. The Hungarian
   algorithm matches tracks and detections by image overlap and 3D distance, first the
   confident detections and then the weak ones.

## Where it fails, and why

![Six failures](docs/media/failures.png)

*White: KITTI label. Orange: this system. The numbers are distances.*

- **Dark, distant cars (top left).** The black car is 48 m away and the estimate is 71 m.
  Of the 42 LiDAR points in its box, only 4 are on the car: the rest come from what is
  behind it.
- **Very close cars (top right).** Below 10 m the median error of cars doubles, to 0.7 m.
  They are cut by the image border, so their size is unknown, and the LiDAR sees through
  their windows: in this example only 262 of the 2 059 points in the box are on the car.
  The error also grows beyond 50 m, where few points are left.

  ![Median distance error against distance](docs/media/distance_error.png)
- **Occlusion (middle left).** A car hides the legs of a pedestrian, so the box is short, the
  person looks farther away than they are, and the points of the background win (36 m instead
  of 14 m). Accepting closer points fixes this case but was worse overall on the tuning
  sequences, because then the poles and signs in front of the objects win. The tracker finds 96 % of the visible cars but 62 % of the largely occluded ones; for
  pedestrians it goes from 86 % to 22 %.
- **Cyclists seen as pedestrians (middle right).** YOLO finds the rider but misses the
  bicycle. This is the main reason for the low score of the class: only 59 % of the fully
  visible cyclists are found.
- **Box conventions (bottom left).** KITTI draws the whole person, including the hidden part;
  YOLO draws what is visible. About half of the pedestrian false positives (1 299 of 2 746
  before applying the KITTI exclusions) overlap a real pedestrian with an IoU between 0.2
  and 0.5: the person was found, but counts as one false positive and one miss.
- **Glass (bottom right).** A car reflected in a shop window is detected and tracked.

Training YOLO on KITTI should help most with the cyclists and the box conventions. It was
left out on purpose, to measure what a general detector gives.
[All the counts](docs/results/failures.md).

## Run it

You need Docker with the NVIDIA Container Toolkit and about 25 GB for the data.

1. Register at [cvlibs.net](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) and
   download the left color images, Velodyne point clouds, GPS/IMU data, calibration and
   labels of the tracking benchmark. Extract the `training` folders into
   `~/datasets/kitti_tracking` (or set `KITTI_ROOT`).
2. Build and export the detector:

   ```bash
   tools/export_yolo.sh                              # creates models/yolov8m.onnx
   docker compose -f docker/compose.yaml up -d --build
   docker compose -f docker/compose.yaml exec dev bash
   colcon build && source install/setup.bash         # inside the container, from here on
   ```
3. Live in RViz (`xhost +si:localuser:$USER` on the host if the window does not open):

   ```bash
   ros2 launch lcf_ros kitti.launch.py sequence:=0019
   ```
4. Repeat the evaluation:

   ```bash
   tools/run_split.sh output/all all
   tools/evaluate.py output/all --split test
   tools/failure_analysis.py output/all
   ctest --test-dir build/lcf_core                   # unit tests
   ```

![RViz with the point cloud and the tracks](docs/media/rviz.png)

## Layout

| Folder | Contents |
|---|---|
| `core/` | C++ library without ROS: KITTI loader, projection, detector, fusion, tracker; command-line apps and tests |
| `ros/` | KITTI player, fusion node, launch file and RViz configuration |
| `tools/` | Export, evaluation, parameter sweep, failure analysis, figures |
| `docs/` | Results and media |

## Data and licenses

The code is under the [MIT license](LICENSE). The YOLOv8 weights are from
[Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0) and are not included.
The images come from the [KITTI dataset](https://www.cvlibs.net/datasets/kitti/), under
[CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/), and so do the figures
made from them:

> A. Geiger, P. Lenz and R. Urtasun, "Are we ready for Autonomous Driving? The KITTI Vision
> Benchmark Suite", CVPR 2012.

## Author

Marcelo De La Torre, Robotics and Digital Systems Engineer (Tecnológico de Monterrey).
Built with the assistance of Claude.
