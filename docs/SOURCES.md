# Footage and models

| Item | Source | Licence | Used for |
|---|---|---|---|
| `gate_lot_am.mp4`, `gate_lot_pm.mp4` | [intel-iot-devkit/sample-videos](https://github.com/intel-iot-devkit/sample-videos): `car-detection`, `person-bicycle-car-detection` | CC BY 4.0 | Daylight flights. High fixed camera, standing in for a hovering drone. |
| `courts.mp4`, `ring_road.mp4`, `north_car_park.mp4`, `sports_field_midnight.mp4` | HIT-UAV night flights, clips via [Aerial_Thermal_Person_Detection](https://github.com/yunusemre04/Aerial_Thermal_Person_Detection). Verified frame by frame against the dataset. | CC BY 4.0 (dataset) | Night flights. Real drone, real altitude and camera angle. |
| Human labels | [HIT-UAV](https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset), Suo et al., Scientific Data 10, 227 (2023) | CC BY 4.0 | Training and scoring |
| `yolox_s.onnx` | [Megvii YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) | Apache 2.0 | Daylight detection |
| `thermalnet.onnx` | Trained here, `training/train_thermal.py` | | Night detection |

Clips were re-encoded. The property, dates, zones and GPS positions are invented.
