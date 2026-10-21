Modèles NBG pour le NPU de l’A733, produits par la chaîne npu/ du dépôt A7S (ACUITY 6.30.22),
utilisés par minicam/allsky/night.py :
- streaknet.nb : détecteur de traînées StreakNet v1 (U-Net, entrée 3×544×960 uint8, (u − 64) × 0,125 σ ;
  32 ms par pose 1080p, tuiles au-delà). Remplace Hough pendant la séquence timelapse.
- tdenoise.nb : débruiteur temporel RAW v1 (5 poses, 4 plans Bayer, entrée 20×544×960 uint8 ; 63 ms),
  appliqué aux séquences FITS avant le montage vidéo.
- dncnn.nb : débruiteur DnCNN 8x32 v1 (corps seul, tuiles 512, uint8), image rendue ; reste utilisé pour
  les séquences JPEG.
StreakNet et le débruiteur temporel ont été appris le 21/10/2026 sur des nuits IMX327 (Pi Zero 2 W).
