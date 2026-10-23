Modèles NBG pour le NPU de l’A733, produits par la chaîne npu/ du dépôt A7S (ACUITY 6.30.22),
utilisés par minicam/allsky/night.py et minicam/api/routes_npu.py :
- streaknet.nb : détecteur de traînées StreakNet v1 (U-Net, entrée 3×544×960 uint8, (u − 64) × 0,125 σ ;
  32 ms par pose 1080p, tuiles au-delà). Remplace Hough pendant la séquence timelapse.
- tdenoise.nb : débruiteur temporel RAW v1 (5 poses, 4 plans Bayer, entrée 20×544×960 uint8 ; 63 ms),
  appliqué aux séquences FITS avant le montage vidéo.
- dncnn.nb : débruiteur DnCNN 8x32 v1 (corps seul, tuiles 512, uint8), image rendue ; reste utilisé pour
  les séquences JPEG.
StreakNet et le débruiteur temporel ont été appris le 21/10/2026 sur des nuits IMX327 (Pi Zero 2 W).
- stackdn.nb : débruiteur d'empilement v2 (U-Net Noise2Noise, 4 plans Bayer R G1 G2 B, entrée 4×544×960
  int16 virgule fixe fl = 10 ; 191 ms par tuile 1080p, chaîne complète 0,36 s), appris le 22/10/2026 sur
  des séances au télescope (IMX327, IMX477). Page Live Stack : empilement affiché seulement.
