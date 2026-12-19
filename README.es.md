# Fusión LiDAR-cámara y tracking multi-objeto

[English version](README.md)

Detecta autos, peatones y ciclistas en datos reales de conducción, mide a qué distancia están
con un LiDAR y sigue a cada uno con un ID estable. Núcleo en C++17, ONNX Runtime en GPU,
ROS 2 Jazzy y evaluación con el benchmark de tracking de KITTI.

![Autos seguidos en una avenida, cámara y vista de pájaro](docs/media/cars.gif)

![Peatones seguidos en una calle concurrida](docs/media/pedestrians.gif)

*Arriba: la cámara, con clase, ID y distancia. Abajo: el mismo instante visto desde arriba, con
la trayectoria de cada objeto. Ambos clips son de secuencias que no se usaron para ajustar.*

## Resultados

En 11 secuencias de prueba (3 908 frames). Los parámetros se eligieron solo con las otras 10, y
YOLO es el modelo de COCO tal como se publica: nunca se entrenó con KITTI.

| Clase | HOTA | MOTA | IDF1 | Cambios de ID | Error mediano de distancia (0-20 / 20-40 / 40+ m) |
|---|---|---|---|---|---|
| Auto | 71.4 | 80.7 | 88.3 | 21 | 0.36 / 0.34 / 0.42 m |
| Peatón | 49.2 | 45.3 | 68.8 | 74 | 0.06 / 0.09 / 0.16 m |
| Ciclista | 39.0 | 25.1 | 53.7 | 7 | 0.27 / 0.27 / 0.22 m |

Tarda unos 18 ms por frame en una RTX 4060 Laptop: 16.6 ms de detección, 1.9 ms de fusión y
0.01 ms de tracking. En CPU (Ryzen 7 7435HS) la detección tarda 238 ms.

HOTA, MOTA e IDF1 se calculan con [TrackEval](https://github.com/JonathonLuiten/TrackEval), que
no tiene clase de ciclista; por eso se evalúan con las reglas de peatón. Son secuencias de
entrenamiento, las únicas con etiquetas públicas, así que los números no se comparan con la
tabla de posiciones de KITTI. Tablas completas: [prueba](docs/results/test.md),
[todas las secuencias](docs/results/all.md).

### ¿El LiDAR ayuda al tracking?

Sí, sobre todo a conservar las identidades. Cada fila quita una parte del sistema:

| | HOTA autos | Cambios de ID autos | HOTA peatones | Cambios de ID peatones |
|---|---|---|---|---|
| Sistema completo | **71.4** | **21** | **49.2** | **74** |
| Sin compensar el movimiento propio | 71.1 | 23 | 47.9 | 87 |
| Asociando solo por caja en la imagen | 68.5 | 91 | 45.4 | 147 |

Dos personas que se cruzan se enciman en la imagen, pero en 3D están a metros una de otra. Los
ciclistas son la excepción: no mejoran (39.0 contra 39.4 de HOTA), porque su problema es la
detección. [Detalles](docs/results/ablation.md).

## Cómo funciona

1. **Proyección.** Un punto LiDAR `X` cae en el píxel `P2 · R_rect · Tr_velo_cam · X`.

   ![Puntos LiDAR sobre la imagen, coloreados por distancia](docs/media/projection.png)
2. **Detección.** YOLO da personas, bicicletas y autos. COCO no tiene ciclistas, así que una
   persona alineada con una bicicleta se convierte en uno; las bicicletas solas se descartan.
3. **Fusión.** RANSAC encuentra el suelo y lo quita. Los puntos restantes de cada caja se separan
   donde hay un hueco en profundidad, y el grupo que más llena la caja, a una profundidad que
   corresponde al tamaño del objeto, da la distancia. El LiDAR solo ve la cara cercana, así que
   el centro se recorre hacia atrás: una constante para personas y bicicletas, y en los autos
   según su ancho visible (de atrás es angosto y profundo; de lado, ancho y poco profundo).
4. **Tracking.** Un filtro de Kalman de velocidad constante por objeto sobre el plano del suelo,
   en un marco fijo: un auto estacionado se queda quieto aunque la cámara se mueva. El algoritmo
   húngaro asocia tracks y detecciones por traslape en la imagen y distancia 3D, primero las
   detecciones confiables y luego las débiles.

## Dónde falla y por qué

![Seis fallas](docs/media/failures.png)

*Blanco: etiqueta de KITTI. Naranja: este sistema. Los números son distancias.*

- **Autos oscuros y lejanos (arriba, izquierda).** El auto negro está a 48 m y se estima a 70 m.
  De los 42 puntos LiDAR de su caja, solo 4 son del auto; el resto viene de lo que hay detrás.
- **Autos muy cercanos (arriba, derecha).** A menos de 10 m el error mediano se duplica, a 0.7 m.
  El borde de la imagen los corta, así que no se conoce su tamaño, y el LiDAR atraviesa los
  vidrios: aquí solo 262 de los 2 059 puntos de la caja están sobre el auto. El error también
  crece después de 50 m, donde quedan pocos puntos.

  ![Error mediano de distancia contra distancia](docs/media/distance_error.png)
- **Oclusión (en medio, izquierda).** Un auto tapa las piernas de un peatón: la caja queda corta,
  la persona parece más lejana y ganan los puntos del fondo (36 m en vez de 14 m). Aceptar puntos
  más cercanos arregla este caso, pero empeoró el total en las secuencias de ajuste, porque
  entonces ganan los postes y señales que están delante. El tracker encuentra el 96 % de los
  autos visibles y el 62 % de los muy tapados; en peatones baja de 86 % a 22 %.
- **Ciclistas vistos como peatones (en medio, derecha).** YOLO ve a la persona pero no la
  bicicleta. Es la causa principal del resultado bajo de la clase: solo se encuentra el 59 % de
  los ciclistas totalmente visibles.
- **Convención de las cajas (abajo, izquierda).** KITTI dibuja a la persona completa, incluida la
  parte tapada; YOLO, solo lo visible. Cerca de la mitad de los falsos positivos de peatón
  (1 299 de 2 746, antes de aplicar las exclusiones de KITTI) se traslapan con un peatón real con
  IoU entre 0.2 y 0.5: la persona se encontró, pero cuenta como un falso positivo y una omisión.
- **Vidrios (abajo, derecha).** Detecta y sigue un auto reflejado en un aparador.

Entrenar YOLO con KITTI es lo que más debería ayudar con los ciclistas y las cajas. Se dejó fuera
a propósito, para medir qué da un detector general. [Todos los conteos](docs/results/failures.md).

## Cómo correrlo

Hace falta Docker con NVIDIA Container Toolkit y unos 25 GB para los datos. Los comandos están en
el [README en inglés](README.md#run-it).

![RViz con la nube de puntos y los tracks](docs/media/rviz.png)

## Datos y licencias

El código usa la [licencia MIT](LICENSE). Los pesos de YOLOv8 son de
[Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0) y no se incluyen. Las
imágenes vienen del [dataset KITTI](https://www.cvlibs.net/datasets/kitti/), bajo
[CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/), igual que las figuras
hechas con ellas:

> A. Geiger, P. Lenz and R. Urtasun, "Are we ready for Autonomous Driving? The KITTI Vision
> Benchmark Suite", CVPR 2012.

## Autor

Marcelo De La Torre, Ingeniero en Robótica y Sistemas Digitales (Tecnológico de Monterrey).
Hecho con la asistencia de Claude.
