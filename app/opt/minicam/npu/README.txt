Modèles NBG pour le NPU de l’A733, produits par la chaîne npu/ du dépôt A7S (ACUITY 6.30.22),
utilisés par minicam/allsky/night.py et minicam/api/routes_npu.py :
- streaknet.nb : détecteur de traînées StreakNet v1 (U-Net, entrée 3×544×960 uint8, (u − 64) × 0,125 σ ;
  32 ms par pose 1080p, tuiles au-delà). Remplace Hough pendant la séquence timelapse.
- streaknet_1088.nb : le même StreakNet v1, entrée 3×1088×1920 (quantification de streaknet.nb reprise
  telle quelle) : poses 4K en une passe, 120 ms au lieu de 288 ms en 9 tuiles.
- tdenoise.nb : débruiteur temporel RAW v1 (5 poses, 4 plans Bayer, entrée 20×544×960 uint8 ; 63 ms),
  appliqué aux séquences FITS avant le montage vidéo.
- dncnn.nb : débruiteur DnCNN 8x32 v1 (corps seul, tuiles 512, uint8), image rendue ; reste utilisé pour
  les séquences JPEG.
StreakNet et le débruiteur temporel ont été appris le 21/10/2026 sur des nuits IMX327 (Pi Zero 2 W).
- stackdn.nb : débruiteur d'empilement v2 (U-Net Noise2Noise, 4 plans Bayer R G1 G2 B, entrée 4×544×960
  int16 virgule fixe fl = 10 ; 191 ms par tuile 1080p, chaîne complète 0,36 s), appris le 22/10/2026 sur
  des séances au télescope (IMX327, IMX477). Page Live Stack : empilement affiché seulement.
- starnet.nb : retrait des étoiles v7 (U-Net, 4 plans Bayer, entrée 4×544×960 int16 virgule fixe fl = 10),
  affiné le 26/10/2026 depuis la v6 (paires synthétiques : banque de PSF optiques, galaxies et nébuleuses
  filamenteuses à garder, séance IMX462 des Dentelles, creux des étoiles et étoiles brillantes pénalisés) ; exact sur
  le NPU (130 ms par tuile, chaîne ≈ 0,3 s en 1080p). Page Live Stack : « Retirer les étoiles ».
- gradnet.onnx : retrait du gradient v1 (U-Net sur l'image réduite 4×144×256, unités du ciel compressées),
  appris le 24/10/2026 (fond sans objets étendus faibles, puis polynôme de degré 3) ; calculé sur le CPU par
  cv2.dnn (≈ 70 ms, chaîne 0,25 s en 1080p, ≈ 1 s en 12 Mpx), pas de NBG. Page Live Stack : « Retirer le gradient ».
- luckydn.nb : débruitage de l'empilement du Lucky Stack v1 (U-Net aveugle RVB -> correction RVB, entrée 3×512×512
  int16 virgule fixe, empilement fond retiré ramené à 0–16), appris le 26/10/2026 en Noise2Noise sur des
  demi-empilements de vidéos de planètes et de la Lune (Pi, SharpCap, ser-player, BiggSky Quick Start Data de
  David Richards) ; exact sur le NPU (58 ms par tuile). Page Lucky Stack : « Débruiter (NPU de la carte) ».
- luckysharp.nb : netteté apprise du Lucky Stack v3 (même format que luckydn.nb, appliquée à l'image débruitée),
  appris le 26/10/2026 sur des scènes synthétiques tirées d'images de sondes et de Hubble (domaine public ou
  CC BY, crédits dans ref_net/CREDITS.tsv) floutées par une PSF Airy + turbulence résiduelle ; exact sur le NPU
  (96 ms par tuile) ; v3 : flous jusqu'à σ 5 px, vidéos encodées en gamma (Pi, MP4). Page Lucky Stack :
  curseur « Netteté apprise », dosé sans recalcul.
- luckysharp_gen.nb : détails inventés du Lucky Stack v5 (même format, même entrée que luckysharp.nb), ce qui
  manque à la v3 : appris le 27/10/2026 en ajout à la v3 figée, fidélité sur le passe-bas seulement, énergie locale
  des détails égale à celle des références, discriminateur conditionnel introduit progressivement. Rend l'énergie
  des détails de la vraie image (≈ 0,9 contre 0,3–0,7 pour la v3 seule) ; une partie est inventée. Page Lucky
  Stack : curseur « Détails inventés ».
