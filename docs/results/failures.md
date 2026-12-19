Labels found by the tracker (IoU >= 0.5, at least 25 px tall):

| Class | visible | partly occluded | largely occluded | 0-20 m | 20-40 m | 40+ m |
|---|---|---|---|---|---|---|
| Car | 96.2 % of 4259 | 87.0 % of 2477 | 62.4 % of 1317 | 90.6 % of 2770 | 85.9 % of 4680 | 83.0 % of 777 |
| Pedestrian | 86.0 % of 6529 | 58.8 % of 1993 | 21.8 % of 1462 | 72.7 % of 7766 | 65.0 % of 2289 | 42.9 % of 42 |
| Cyclist | 59.1 % of 861 | 28.8 % of 465 | 4.2 % of 72 | 64.1 % of 696 | 27.1 % of 667 | 52.8 % of 36 |

False positives by cause:

| Class | Cause | Boxes |
|---|---|---|
| Car | loose box (IoU 0.2-0.5) | 418 |
| Car | nothing labeled there | 288 |
| Car | labeled as Van | 248 |
| Car | duplicate box | 17 |
| Pedestrian | loose box (IoU 0.2-0.5) | 1299 |
| Pedestrian | nothing labeled there | 1096 |
| Pedestrian | labeled as Person | 199 |
| Pedestrian | labeled as Cyclist | 137 |
| Pedestrian | duplicate box | 14 |
| Pedestrian | labeled as Car | 1 |
| Cyclist | loose box (IoU 0.2-0.5) | 147 |
| Cyclist | nothing labeled there | 111 |
| Cyclist | labeled as Pedestrian | 19 |
| Cyclist | labeled as Car | 4 |

Distance errors above 2 m, by occlusion of the label:

| Class | visible | partly occluded | largely occluded |
|---|---|---|---|
| Car | 2.6 % of 5044 | 3.6 % of 2349 | 16.1 % of 865 |
| Pedestrian | 0.1 % of 5616 | 1.0 % of 1174 | 8.4 % of 322 |
| Cyclist | 0.0 % of 509 | 3.0 % of 134 | 100.0 % of 3 |
