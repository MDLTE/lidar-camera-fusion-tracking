Ablation on the test split. Settings are changes over the defaults (tools/sweep.py --split test).
```
defaults
   Car        HOTA 71.74 AssA 78.37 MOTA 80.53 IDSW  24 FP  719 FN  888 | mean error (bias) 0.82(+0.42) 0.65(+0.08) 1.19(-0.07)
   Pedestrian HOTA 49.22 AssA 54.62 MOTA 45.34 IDSW  74 FP 2546 FN 2730 | mean error (bias) 0.12(+0.03) 0.19(+0.07) 0.23(+0.11)
   Cyclist    HOTA 38.98 AssA 51.18 MOTA 25.07 IDSW   7 FP  281 FN  722 | mean error (bias) 0.31(+0.25) 0.35(+0.26) 0.22(+0.22)
associate_3d=0
   Car        HOTA 68.45 AssA 72.10 MOTA 79.89 IDSW  91 FP  538 FN 1056 | mean error (bias) 0.83(+0.42) 0.65(+0.09) 1.54(-0.08)
   Pedestrian HOTA 45.39 AssA 47.54 MOTA 46.66 IDSW 147 FP 2035 FN 3038 | mean error (bias) 0.12(+0.03) 0.14(+0.06) 0.23(+0.15)
   Cyclist    HOTA 39.36 AssA 52.19 MOTA 27.37 IDSW   8 FP  283 FN  688 | mean error (bias) 0.31(+0.27) 0.30(+0.28) 0.22(+0.22)
ego_motion=0
   Car        HOTA 71.42 AssA 77.75 MOTA 80.44 IDSW  28 FP  709 FN  902 | mean error (bias) 0.86(+0.46) 0.69(+0.10) 1.35(+0.02)
   Pedestrian HOTA 47.94 AssA 52.50 MOTA 45.41 IDSW  87 FP 2452 FN 2804 | mean error (bias) 0.19(+0.00) 0.26(+0.09) 0.34(+0.22)
   Cyclist    HOTA 39.00 AssA 52.15 MOTA 25.82 IDSW  10 FP  275 FN  715 | mean error (bias) 0.31(+0.19) 0.31(+0.07) 0.43(+0.39)
associate_3d=0 ego_motion=0
   Car        HOTA 68.45 AssA 72.10 MOTA 79.89 IDSW  91 FP  538 FN 1056 | mean error (bias) 0.86(+0.45) 0.68(+0.10) 1.63(+0.00)
   Pedestrian HOTA 45.39 AssA 47.54 MOTA 46.66 IDSW 147 FP 2035 FN 3038 | mean error (bias) 0.18(+0.01) 0.20(+0.09) 0.38(+0.33)
   Cyclist    HOTA 39.36 AssA 52.19 MOTA 27.37 IDSW   8 FP  283 FN  688 | mean error (bias) 0.30(+0.20) 0.27(+0.07) 0.43(+0.39)
```
