# Multicam A7S

Portage de **Multicam** (caméra astro / allsky pilotée depuis une page web)
du Raspberry Pi Zero 2 W vers la **Radxa Cubie A7S** (Allwinner A733,
2× Cortex-A76 + 6× Cortex-A55, GPU PowerVR BXM, NPU 3 TOPS, Wi-Fi 6).

Même interface et mêmes fonctions que Multicam : aperçu en direct, photos
FITS/PNG, timelapse, **Live Stack** et **Lucky Stack** empilés dans le
navigateur à partir du flux RAW, présélection des images sur la carte avant
envoi Wi-Fi, catalogue GoTo, guidage. Ce qui change est en dessous :
libcamera/Picamera2 et l'ISP du Pi sont remplacés par une **capture V4L2
directe** du VIN Allwinner et un **rendu couleur logiciel** (OpenCV, Halide).

État au 17 octobre 2026 : capteurs **IMX327** (module Innomaker, 1080p,
540p, 480p) et **IMX477** (caméra HQ, 13 modes jusqu'à 4056×3040) validés
de bout en bout. Mise à jour du 23 octobre : **IMX585** (module Soho Enterprise) validé :
tous les modes, zone capteur, bascule LCG/HCG automatique et ClearHDR. Drivers
IMX462 et IMX662 écrits, pas encore essayés sur la carte ; **IMX678 validé le 30 octobre** (voir le tableau). Timelapse allsky avec vidéo MP4, débruitage sur le
NPU et détection des traînées sur la carte. Mise à jour du 21 octobre :
détection des traînées et débruitage temporel par réseaux appris, sur le NPU.
Mise à jour du 25 octobre : traitements du **Live Stack** sur la carte (débruitage NPU, retrait des
étoiles, nettoyage des résidus, retrait du gradient, correction de la coma et des couleurs des
étoiles), recomposition des étoiles réglable, carte de forme des étoiles, bouton Pause, tramage de
l'affichage, compression HDR en étirement manuel.
Mise à jour du 26 octobre : **Lucky Stack** débruité et accentué par réseaux appris sur le NPU de la
carte ; recadrage de l'empilement du Live Stack ; **bascule LCG/HCG automatique de l'IMX327**.
Mise à jour du 14 décembre : plate solving de Rpicamera3 (Live Stack, allsky) ; une seconde A7S
peut servir de **caméra de guidage** à la place du M8S (OnStep en USB, Wi-Fi 5 GHz), avec la
**mise en station polaire** pilotée depuis la caméra principale : écrit et vérifié sans ciel ni
monture, essais à la réception de la nouvelle carte.

---

## Sommaire

1. [Matériel](#matériel)
2. [Ce qui marche](#ce-qui-marche)
3. [Différences avec Multicam sur Raspberry Pi](#différences-avec-multicam-sur-raspberry-pi)
4. [Architecture](#architecture)
5. [Arborescence](#arborescence)
6. [Installation](#installation)
7. [Utilisation](#utilisation)
8. [Mesures](#mesures)
9. [Pièges connus et règles de manipulation](#pièges-connus-et-règles-de-manipulation)
10. [Limites et chantiers](#limites-et-chantiers)
11. [Origine et licences](#origine-et-licences)

---

## Matériel

| Élément | Modèle | Remarques |
|---|---|---|
| Carte | Radxa Cubie A7S, 4 Go | Debian 13 CLI de Radxa, kernel BSP `6.6.98-5-aw2511` |
| Capteur | Innomaker CAM-MIPI327RAW (Sony IMX327, 1920×1080, 12 bits, RGGB) | Oscillateur 74,25 MHz et régulateurs sur le module ; I2C à l'adresse 0x1a |
| Capteur (autre) | Raspberry Pi HQ Camera (Sony IMX477, 4056×3040, 12 bits) | Alimentée par PE8 (broche 11 de la nappe), répond 173 ms après la mise sous tension ; 2 voies à 900 Mb/s |
| Nappe | 15 → 31 broches « même côté » (type ROCK 5, v1.1) | Connecteur caméra 31 broches de l'A7S (J5) : CSI1 / MIPI1, I2C sur TWI3 (PE3/PE4) |
| Carte SD | UHS-I (SDR104) | 88 Mo/s en lecture, 68 Mo/s en écriture mesurés |
| Refroidissement | Dissipateur bien fixé, idéalement ventilateur 5 V | Le SoC dépasse 60 °C (seuil de bridage) sans dissipateur efficace |
| Alimentation | USB-C, 5 V 3 A | |
| Option | Adaptateur USB-série 3,3 V sur l'UART de debug | Uniquement pour le diagnostic, voir [Pièges](#pièges-connus-et-règles-de-manipulation) |

---

## Ce qui marche

| Fonction | État sur l'A7S |
|---|---|
| Aperçu en direct (page principale) | Oui, couleur, pleine résolution, 10 i/s |
| Pose 0,1 ms – 120 s, gain ×1 – ×64 | Oui, pose exacte de 0,1 s à 115 s (mesurée) |
| Modes 1080p / 540p / 480p | Oui, 60 / 112 / 125 i/s sans image perdue (comme le Pi) |
| Photo FITS (RAW 12 bits, BAYERPAT, EXPTIME, GAIN, BLKLEVEL) | Oui |
| Photo PNG, galerie photos (PNG, FITS, SER, téléchargement) | Oui |
| Timelapse (RAW FITS, JPEG, PNG) | Oui (même code que Multicam) |
| Live Stack, Lucky Stack (flux `/ws/raw`) | Oui |
| Live Stack : débruitage, retrait des étoiles, nettoyage des résidus, gradient, coma (sur la carte) | Oui (25/10), sur l'empilement affiché ; le FITS reste brut |
| Live Stack : carte de forme des étoiles (coma, tilt, suivi) | Oui (25/10), mesurée dans le navigateur |
| Direct avant lancement (Live Stack, Lucky Stack) | Oui, avec l'étirement et les couleurs de la page ; pose et gain visibles |
| Timelapse allsky : vidéo MP4 en fin de séquence, débruitage NPU, traînées | Oui (moteur AllskyStudio sur la carte) ; StreakNet et débruiteur temporel sur le NPU (21/10) ; classement satellite / avion / météore encore par règles |
| Rejouer une session enregistrée (traînées + vidéo), réglages vidéo (cadence, qualité, codec, traînée EMA ou rémanence) | Oui (galerie et page Timelapse) |
| Objets fixes (arbre, toit) : carte de fréquentation automatique et zone d'exclusion dessinée | Oui (30/10) ; nuit près d'un arbre : −95 % de fausses traînées sans la zone, vraies traînées gardées |
| Enregistrer seulement les événements (poses autour d'une traînée, choix avions / météores / satellites) | Oui (30/10) ; ±5 poses et une pose de fond par minute ; essai de nuit à faire |
| Ralenti automatique au montage autour des météores détectés (avions, objets fixes et changements de lumière écartés) | Oui (06/11) ; option « Ralenti météores » ; 14 météores sur 16 couverts sur la vidéo de la nuit du 01/11, à confirmer sur une nuit JPEG avec détection active |
| Plate solving (service `minicam-platesolve`, Skyshot Solver gardé ouvert derrière un socket systemd, arrêté après 5 min sans requête, 500 Mo au plus) | Oui (14/11) : section « Plate solving » de la page Live Stack (centre, échelle, rotation, objets du champ, direction d'une cible sur le direct) ; **coordonnées dans les FITS du Live Stack** (15/11) : l'empilement est résolu à l'enregistrement et le FITS reçoit un WCS complet (CRVAL, CRPIX, CD, SIP), RA/DEC, OBJCTRA/OBJCTDEC et la cible (OBJECT), sinon le centre du cadrage (PLTSOLVD = F) ; 0,1–0,2 s par trame avec l'échelle connue, ≈ 0,2 s en aveugle ; **préparation reprise de Rpicamera3** (14/12) : ≈ 2 s de pose moyennés (10 trames au plus), médiane 3×3 contre les pixels chauds sur les capteurs ≥ 3000 px, étirement linéaire fond → étoiles (RAW allsky IMX678 : résolu, 335 étoiles sur une trame et 484 sur 10, là où l'ancienne préparation échouait) ; dernière solution gardée sur le disque (`/var/lib/minicam/platesolve_last.json`), son échelle resservant après un redémarrage ; pas encore essayé sur le ciel réel en Live Stack |
| Constellations sur les timelapses allsky (lignes, noms, étoiles brillantes, objets du catalogue) | Oui (14/11) : option « Constellations » de la vidéo (montage, Refaire la vidéo, Rejouer) et case sous l'aperçu du timelapse ; étalonnage fisheye par séance (`skycal.json`) puis rotation sidérale ; nuit complète 4K tracée juste, montage ≈ 1 s plus long par pose ; **étalonnage repris de Rpicamera3** (14/12) : moyenne des poses des 2 dernières minutes (10 au plus), petites images (IMX327/462) en pleine taille, étirement fond → étoiles, essai au plus une fois par minute (30 au plus) sur les poses en mémoire (marche aussi en mode « événements »), cercle de l'objectif détecté, tracé seulement là où l'aller-retour pixel ↔ ciel est juste et lignes coupées aux sauts ; sur les 3 séances 4K de la carte : toutes résolues (848 étoiles au lieu de 334 ; deux jamais étalonnées avant) ; état (centre, champ, erreur) affiché sous l'aperçu ; aperçu en direct pas encore essayé de nuit |
| Présélection Lucky Stack sur la carte | Oui, toutes les images analysées (60 / 112 / 125 i/s) |
| Enregistrement SER sur la carte (8 ou 16 bits, ROI) | Oui, tampon RAM vidé vers la SD (~72 Mo/s) |
| Balance des blancs | Automatique (gray world) par défaut, ou manuelle |
| Heure prise sur le navigateur (pas de NTP sur le point d'accès) | Oui |
| Point d'accès Wi-Fi `MULTICAM` | Oui, Wi-Fi 6 (HE), 5 GHz, canal 149, 80 MHz |
| Éteindre depuis la page, LED | Oui |
| Redémarrer depuis la page | **Non** : impossible sur cette carte (voir Pièges) |
| Choix du capteur (page Système) | Oui : change l'overlay actif, puis arrêt et cycle d'alimentation |
| Orientation de l'image (page Système) | Oui : normale, 180°, miroir gauche-droite ou haut-bas (capteur monté à l'envers, Newton, renvoi coudé), faite par le capteur (paramètre `flip` des drivers) : aperçu, photos, SER et empilements dans le même sens, sans redémarrage, gardée par capteur. Mesurée sur l'IMX327 (Bayer RGGB conservé) ; IMX462, IMX477 (Bayer recalculé, il suit le retournement), IMX585/678/662 : non mesurés |
| Wi-Fi client, mode INDI | Masqués : propres au Pi |
| IMX477 (caméra HQ) | Oui : 13 modes aux cadences calculées, 12 Mpx en RAW ; **zone capteur** : fenêtre déplacée sur le capteur pendant le flux (clic sur l'aperçu), zone libre 256×128…4048×3040 (804 i/s en 256×128, 227 i/s en 832×576) |
| Zone capteur IMX327/IMX462 | Oui : bandes 540/480 centrées et déplaçables pendant le flux (lignes sur le capteur, largeur en logiciel), hauteur libre 64…1080 (544 i/s en 1920×64) |
| IMX585 (module Soho Enterprise) | Oui, **en 4 voies MIPI** (nappe Radxa 31→22, `/etc/modprobe.d/imx585-mipi.conf`) : 3840×2160 30 i/s, 1916×1080 115 i/s, 1280×720 191 i/s, 640×480 271 i/s, 1920×1080 binné 69 i/s (moyenne 2×2 numérique sur la puce, même S/B qu'un binning logiciel) ; en 2 voies : 15 / 58 / 125 / 237 / 60 ; **zone capteur** (fenêtre déplacée pendant le flux, zone libre 256×128…3840×2160, 710 i/s en 256×128 ; lien limité à 891 Mb/s par voie : 1188/1440 inutilisables sur l'A733) |
| IMX327 : gain LCG/HCG | Bascule automatique dans le driver à partir de ×3 (HCG ×2,535 mesuré sur le module Innomaker, sans saut de luminosité), environ 26 % de bruit de lecture en moins à gain égal, gain jusqu'à ×162, pastille LCG/HCG à côté du gain |
| IMX585 : gain LCG/HCG | Bascule automatique dans le driver à partir de ×19 (HCG ×5,85, sans saut de luminosité mesuré), gain jusqu'à ×374, pastille LCG/HCG à côté du gain |
| IMX585 : ClearHDR | Case à côté du gain : fusion HG/LG sur le capteur, RAW12 compressé puis linéarisé en 16 bits par Multicam (FITS, SER), cadence moitié (binné 30 i/s), gain ≤ ×15,85. Le RAW16 linéaire du Pi est impossible : le TDM de l'A733 n'accepte que 8/10/12 bits |
| IMX678 (module Soho Enterprise SE678MBD-C) | Oui, **en 4 voies** (`/etc/modprobe.d/imx678-mipi.conf`) : 3840×2160 30 i/s, 1916×1080 115 i/s, 1280×720 167 i/s, 640×480 237 i/s, binné 30 i/s (2 voies : 15 / 58 / 125 / 237 / 15) ; Bayer RGGB dans les 4 orientations ; bascule LCG/HCG automatique dès ×8 (HCG ×2,48), gain jusqu'à ×159. Module alimenté en 5 V à part (allumé avant ou avec la carte, jamais à chaud) ; **pas sur le 5 V du connecteur GPIO de la carte** : la carte se fige sous charge (hub USB qui décroche), aucun souci sur une alimentation séparée. **Bandes horizontales à gain élevé, propres au module** (6 à 10 fois celles d'un IMX462 dans les mêmes conditions ; 3 à 4 fois plus faibles en HCG qu'en LCG) : **corrigées au montage des timelapses** (voir plus bas) |
| IMX462, IMX662 | Drivers et overlays prêts, non essayés |

---

## Différences avec Multicam sur Raspberry Pi

**Pas d'ISP, pas de libcamera.** Sur le Pi, l'ISP fournit le flux couleur
« main » (dématriçage, balance des blancs, matrice couleur, débruitage). Sur
l'A7S, l'ISP de l'A733 existe mais n'a pas de profil pour l'IMX327 (dominante
magenta) : le flux couleur est calculé en logiciel à partir du RAW. Les
réglages « Image » (contraste, luminosité, saturation, netteté, balance des
blancs) agissent sur ce rendu, donc sur l'aperçu et les photos PNG/JPEG,
**jamais sur le RAW** (FITS, Live et Lucky Stack). La réduction de bruit,
sans équivalent, a été retirée de l'interface.

**RAW non empaqueté.** Le VIN livre chaque pixel sur 16 bits (valeurs
0–4095), et non en CSI-2 empaqueté (3 octets pour 2 pixels) comme
libcamera. Les fonctions de dépaquetage de Multicam acceptent les deux.

**Liaison MIPI à 891 Mb/s par voie** (2 voies, HMAX 2200), comme sur le Pi :
1080p à 60 i/s, 540p à 112,5, 480p à 125. Le driver démarre à 445,5 Mb/s
(cadences moitié) ; `app/install.sh` installe `/etc/modprobe.d/imx327-mipi.conf`
(`options imx327_mipi mipi_891=1`). Le paramètre se change aussi à chaud,
entre deux flux : `/sys/module/imx327_mipi/parameters/mipi_891`. Le
récepteur de l'A733 règle seul son temps de settle d'après le débit mesuré.

**Pas de mode 720p** pour l'instant (le driver n'a que 1080p, 540p et 480p).

**Bandes 540p/480p en haut du capteur**, comme sur le Pi : le driver réduit
le nombre de lignes lues, sans décalage vertical. La largeur est recadrée au
centre par Multicam (960 et 640 pixels).

**Rouge et bleu** : l'interface de Multicam inversait les champs de balance
des blancs (compensation propre au Pi) ; ici l'ordre Bayer RGGB est vérifié
et les champs sont dans le bon sens.

**Page Système** : pas de redémarrage logiciel (remplacé par une note) ; le
choix du capteur active l'overlay voulu (`minicam-select-sensor`) puis éteint
la carte, à rallumer par un cycle d'alimentation ; l'orientation de l'image
passe par `minicam-sensor-flip` (sudo limité : `/etc/modprobe.d/minicam-<capteur>-flip.conf`
et `/sys/module/<capteur>_mipi/parameters/flip`), puis la caméra est rouverte ; pas de gestion Wi-Fi client (wlan0 sert au point
d'accès), pas de mode INDI. Le bouton LED pilote les deux LED de la carte
(verte « sys » et bleue « user »).

---

## Architecture

```
IMX327 ──MIPI 2 voies──► VIN A733 (CSI1/MIPI1, ISP en passe-plat)
   ▲  I2C (TWI3)                │  /dev/video0 : V4L2 MPLANE, RG12 sur 16 bits
   │                            ▼
driver imx327_mipi      camera/v4l2cam.py   (ctypes : ioctl + USERPTR, sans libcamera)
(pose, gain sur                 │  fil de capture : copie des images à la demande
/dev/v4l-subdevN)               ▼
                        camera/controller.py (même interface que la version Picamera2)
                          ├─ capture_raw()        → FITS, /ws/raw (Live/Lucky Stack)
                          ├─ fonctions de rappel  → présélection Lucky (camera/request.py),
                          │                         enregistrement SER (api/routes_ser.py)
                          ├─ capture_frame()      → PNG, timelapse : tables + dématriçage OpenCV
                          └─ capture_preview()    → aperçu : même rendu, pleine résolution
                                │
                        FastAPI / uvicorn (port 8000) ──► navigateur (WebGPU / CPU)
```

- **`v4l2cam.py`** reprend la séquence d'ioctl du programme de test
  d'Allwinner : `S_INPUT` → `S_PARM` (mode vidéo) → `S_FMT` MPLANE Bayer →
  `REQBUFS` → `QBUF` → `STREAMON` → `DQBUF`/`QBUF`. Il demande une
  cadence de 1000 i/s : le driver la ramène au maximum du mode, et la pose
  l'allonge si besoin.
- **Tampons en USERPTR** (8, mémoire allouée par l'application) : les
  tampons MMAP du VIN sont non cachés (copie d'une image 1080p en 5,9 ms,
  lecture non séquentielle bien pire) ; en USERPTR, le VIN écrit par l'IOMMU
  dans de la mémoire ordinaire et vb2 synchronise le cache : copie en 0,7 ms.
  Le tampon doit faire la taille du `queue_setup` du VIN (4 177 920 octets en
  1080p), plus que `sizeimage`. Repli automatique sur MMAP.
- **Pose et gain** se règlent sur le subdev du capteur (`/dev/v4l-subdevN`),
  pas sur `/dev/video0` : avec l'ISP dans la chaîne, le VIN y renvoie ces
  contrôles vers l'ISP, qui les ignore en RAW. Pose en lignes Q4 (16 = une
  ligne de 29,63 µs), gain linéaire Q4 (16 = ×1). Un changement est pris en
  compte après 2 images (REGHOLD du capteur).
- **Copie à la demande** : le fil de capture rend au driver, sans les lire,
  les images que personne n'attend ; il copie une image (0,7 ms en 1080p)
  seulement si une capture l'attend ou si une fonction de rappel est inscrite.
- **OpenCV sur un seul thread** (`cv2.setNumThreads(1)`) : son pool interne
  découpait chaque petit calcul de la présélection sur les 8 cœurs, dont les
  threads tournaient ensuite à vide (189 → 85 % d'un cœur à 125 i/s).
- **Enregistrement SER** (`api/routes_ser.py`) : chaque image est recadrée
  au ROI, convertie en 8 bits (octet de poids fort) ou 16 bits (12 bits
  alignés en haut, comme `/ws/raw`), rangée dans un tampon circulaire en RAM
  (mémoire libre moins 700 Mo, au plus 3 Go), qu'un thread vide vers
  `/photos` (écriture bufferisée, `fdatasync` et abandon du cache tous les
  64 Mo). Tampon plein : les images suivantes sont perdues (comptées) jusqu'à
  ce qu'il se libère, l'enregistrement continue au débit de la SD et les trous
  se voient dans les horodatages du fichier. Format SER v3 avec horodatages
  UTC par image.
- **Rendu couleur** : trois tables de 4096 entrées (R, G, B) font en une
  seule passe noir (240), balance des blancs, luminosité/contraste et gamma
  ~sRGB ; puis dématriçage OpenCV en pleine résolution, pour les photos
  comme pour l'aperçu. Le rendu demi-résolution en Halide
  (`native/libdevelop.so` : chaque carré 2×2 donne un pixel, 1,6 ms) reste
  dans le code mais n'est plus utilisé par l'aperçu.
- **Balance des blancs automatique** : moyennes des plans R, G, B du RAW
  sous-échantillonné, gains lissés d'une image à l'autre.
- **Direct avant lancement** (`web/lucky_live.js`) : même flux `/ws/raw` et
  mêmes réglages que l'empilement. Chaque image est réduite d'un pixel par
  carré de Bayer et affichée avec l'étirement de la page : en Lucky Stack, les
  paramètres (percentiles, balance, courbe) sont calculés sur un échantillon
  et appliqués par un shader WebGPU (2,9 i/s en 4056×3040, limite du Wi-Fi) ;
  en Live Stack, rendu complet du stacker sur le CPU. Quand pose ou gain
  changent, l'étirement est figé pour que le changement se voie ; bouger un
  réglage d'affichage le recale.
- **Traitements de l'empilement affiché (Live Stack)** : la page envoie la
  mosaïque empilée à `/npu/stackdn` ; la carte applique dans l'ordre, selon
  les cases cochées : retrait du **gradient** (`gradient.py`, petit réseau sur
  l'image réduite par `cv2.dnn`, puis polynôme de degré 3), retrait des
  **étoiles** (`starless.py`, `npu/starnet.nb`, U-Net appris sur des paires
  synthétiques ; 133 ms de NPU par tuile 1080p), **nettoyage des résidus**
  d'étoiles et des pixels chauds (`residue.py`), **correction de la coma** sur
  la couche d'étoiles seule (`coma.py` : rouge et bleu réalignés sur le vert
  zone par zone, puis un filtre de Wiener par zone et par couleur vers la
  forme ronde de la zone la plus nette), **débruitage** (`stackdn.py`,
  `npu/stackdn.nb`). La couche d'étoiles revient séparément et la page la
  recompose à l'affichage (curseurs « Étoiles remises » et « Étirement des
  étoiles », fusion écran, avant les retouches de couleur) ; en attendant un
  nouveau résultat, la correction précédente reste appliquée. La
  déconvolution de la page s'applique alors à la couche d'étoiles seule. La
  **carte de forme** (`web/star_shape.js`) superpose à l'aperçu la forme
  moyenne des étoiles par zone (allongement, queue de coma, taille, centre
  optique). Environ 1 à 5 s par aperçu selon les options, sur le CPU et le NPU
  de la carte.
- **Lucky Stack sur le NPU** : la page envoie l'empilement RVB à
  `/npu/luckydn` ; la carte renvoie des corrections dosées dans la page sans
  recalcul. **Débruitage** (`luckydn.py`, `npu/luckydn.nb`, Noise2Noise appris
  sur des demi-empilements de vidéos de planètes et de la Lune, 58 ms par
  tuile 512²), case « Débruiter (NPU de la carte) ». **Netteté apprise**
  (`npu/luckysharp.nb`, 96 ms par tuile), curseur du même nom : U-Net appris à
  défaire le flou d'un empilement Lucky (diffraction, turbulence résiduelle
  jusqu'à σ 5 px, vidéos linéaires ou encodées en gamma) sur des images de
  sondes et de Hubble ramenées à l'échantillonnage de l'A7S. **Détails
  inventés** (`npu/luckysharp_gen.nb`, 96 ms par tuile), second curseur qui
  s'ajoute à la netteté : modèle génératif appris en complément de la netteté
  apprise, fidèle sur les grandes structures, qui rend la quantité de détails
  fins des images de référence (une partie est inventée ; à doser, vers 50 %).
  Données d'apprentissage : vidéos personnelles, ser-player (Jupiter, Mars),
  **BiggSky Quick Start Data (David Richards)** ; références : Wikimedia
  Commons, domaine public (NASA, JPL, SSI, LROC, MSSS, ESA/Hubble) ou CC BY
  (Kevin M. Gill, CC BY 2.0).
- **Allsky** (`minicam/allsky/`) : modèles appris dans `npu/allsky` du dépôt
  de travail A7S, sur de vraies nuits IMX327, exécutés sur le NPU par ctypes
  sur `libNBGlinker.so` du système (`npu.py`, tuiles au-delà de 1080p) :
  - **Traînées** pendant la séquence : `streaks.py` avec **StreakNet**
    (`npu/streaknet.nb`, petit U-Net, 32 ms de NPU, 100 ms par pose 1080p en
    tout). 50 % de détection à SNR ≈ 1 par pixel (Hough : ≈ 8), au niveau du
    filtre adapté ; 0,02–0,05 fausse détection par pose grâce à une
    hystérésis temporelle (traînée faible gardée si elle prolonge celle de la
    pose précédente) et au rejet des objets fixes (fils, poteaux). Hough reste
    le secours sans modèle. Vignettes et `streaks.json` par session.
    Calculs par pixel autour du réseau en **Halide** (`native/streakprep_gen.cpp`,
    identiques au bit près au code numpy de secours) et, pour la 4K, StreakNet
    en une passe 1088×1920 (`npu/streaknet_1088.nb`, réseau affiné sur les fausses détections de l'IMX678) :
    64 ms par pose 1080p, 210 ms par pose 4K (665 ms avant).
  - **Objets fixes** : une carte de fréquentation qui s'efface lentement (demi-vie
    ≈ 350 poses) écarte les traînées qui retombent là où beaucoup d'autres ont
    été vues (arbre au vent, toit) ; la page Timelapse permet aussi de peindre
    une **zone d'exclusion** sur l'aperçu ou sur une pose d'une séance (avec
    ses traînées affichées), utilisée par les séquences suivantes et les rejeux.
  - **Événements seulement** (option de la page Timelapse) : seules les poses
    autour d'une traînée des types choisis sont écrites (5 avant, 5 après),
    plus une pose de fond par minute ; une nuit complète en FITS 1080p fait
    sinon ≈ 80 Go (4K : > 300 Go).
  - **Montage** en fin de séquence : pour les FITS, **débruitage temporel**
    (`tdenoise.py`, `npu/tdenoise.nb`, 5 poses, appris sans image propre par
    Neighbor2Neighbor ; bruit du fond ÷ 5 ; 63 ms de NPU, 0,28 s par pose
    1080p avec la lecture et l'écriture), traînées protégées des fantômes et
    accentuées ×1,3, rémanence « comète » en option ; puis vidéo MP4 par le
    moteur d'AllskyStudio (chargé sans interface), avec l'EMA en option. Les
    séquences JPEG sont débruitées **à la lecture** par un DnCNN appris sur
    les nuits JPEG de l'IMX678 (`npu/dncnn_jpeg.nb`, cible = débruiteur
    temporel ; 1,65 s par pose 4K contre 2,4 s pour l'ancien DnCNN après rendu,
    sans points de couleur ; couleur des grandes zones rendue) ; sans ce
    fichier, ancien DnCNN image par image (`dncnn.nb`).
  - **Date et heure** de chaque pose en bas à droite de la vidéo (option de
    la page Timelapse, par défaut) : heure d'écriture de la pose d'origine,
    heure locale de la carte, tous formats (JPEG, PNG, FITS), rejeux compris.
  - **Courbe de capture asinh** (« Courbe » dans les réglages ; défaut
    gamma 2,2) : point noir de chaque canal posé sur le fond du ciel mesuré à
    chaque pose (lissé), piédestal 2 σ, `asinh` avec le fond à 0,15 ; même
    coût que la table gamma, ciel neutre, plus d'étoiles. Le montage ne
    réétire pas ces séances. Réglages conseillés : contraste 1, saturation ≈ 1,5.
    Curseur « Fond » (5–30 %, défaut 15 %) : niveau du ciel et force de l'étirement.
    En asinh, le gain automatique (et « Mesurer ») prend le fond du ciel de la
    dernière pose rendu comme en gamma : même échelle de « Luminosité cible ».
  - **Bandes de lignes de l'IMX678** retirées avant le débruitage
    (`allsky/rowfix.py`, poses dont l'en-tête FITS dit `INSTRUME = IMX678`) :
    médiane de chaque ligne par couleur, moins sa médiane glissante verticale
    sur 61 lignes (dégradés, horizon et arbres gardés), soustraite de la
    ligne ; 10,2 → 2,7 ADU sur une nuit 4K, 150 ms par pose ; FITS laissés
    bruts (`rowfix: true` dans `session_info.json`).
  - **Vitesse du montage 4K** (nuit JPEG du 01/11, sans débruitage) : 5,0 →
    **0,84 s par pose**. Rendu d'AllskyStudio en **Halide** (`native/render_gen.cpp`,
    `allsky/fastrender.py` : 4,2 → 0,47 s par image 4K, ≤ 1 niveau d'écart sur
    0,001 % des pixels ; repli numpy pour contraste local, HDR, ondelettes) ;
    **encodeur H.264 matériel de l'A733** (`native/aw_venc.c`, bibliothèque
    Allwinner `libcedarc-dev-2.0.0-arm64` du dépôt Radxa — la 3.0.0 ne crée pas
    l'encodeur —, `/dev/cedar_dev_ve2`, règle udev `system/99-cedar-venc.rules`) :
    QP fixe = CRF + 4, profil High, sans le saut de blocs des réglages de
    vidéosurveillance, NV12 BT.709 par Halide, MP4 par `ffmpeg -c copy` ;
    ≈ 0,02 s de processeur par image 4K au lieu de 3,2 s (x264), x264 en repli.
    Débruitage temporel des FITS 4K 2,43 → **0,92 s par pose** (2 poses en
    parallèle, chaque pose quantifiée une fois ; résultat identique au bit près).
  - **Débruitage ⇒ détection** : cocher le débruitage active la détection des
    traînées, qui protège les objets mobiles (sans elle, un satellite est fondu
    sur 5 poses) ; « Refaire la vidéo » d'une séance FITS sans détection
    enregistrée lance un rejeu.
  - **Mémoire (carte de 4 Go, sans swap)** : en 4K, lecture anticipée et
    rendus bornés (un rendu à la fois), H.265 remplacé par H.264 quand il ne
    tient pas (`video_codec_used`) ; le service est plafonné
    (`MemoryMax=3300M`) : au pire seul le service est tué, la carte ne fige
    pas. Pas de zram (essayé : la carte s'enlise au lieu de tuer le service).
  - **Gain automatique** : la « luminosité cible » est la moyenne du RAW
    linéaire ramenée sur 0–255 (bien plus sombre que l'aperçu étiré, défaut 30) ;
    bouton **« Mesurer »** (une pose aux réglages actuels, dans la même échelle)
    puis « Utiliser ». Le gain s'écrit sans faire perdre de poses (il ne change
    que si la luminosité s'écarte de plus de 15 % de la cible), le GAIN des FITS
    suit le gain réellement appliqué ; le plafond du champ suit le capteur.
  - **JPEG de l'IMX678** : bandes de lignes retirées du RAW avant développement.
  - **Réglages vidéo** (page Timelapse) : cadence 12–60 i/s, qualité (CRF 23
    / 18 / 14), H.264 ou H.265 10 bits, traînée (rémanence ou EMA). La galerie
    peut **rejouer** une session (détection refaite, puis vidéo), y compris
    une séquence enregistrée par un autre appareil.
- **Boucle d'aperçu** : 10 i/s (la page interroge toutes les 100 ms), en
  pause quand aucun client ne demande d'image depuis 3 s.

---

## Arborescence

```
app/                         application (installée dans /opt/minicam)
  install.sh                 installation / mise à jour sur la carte
  etc/systemd/system/        service minicam-api (utilisateur radxa, port 8000)
  system/                    droits root limités : sudoers, minicam-settime, règle udev des LED
  opt/minicam/src/minicam/   serveur Python (FastAPI)
    camera/v4l2cam.py        capture V4L2
    camera/controller.py     contrôleur caméra (remplace la version Picamera2)
    camera/request.py        équivalents de request/MappedArray de Picamera2
    camera/sensors.py        profils capteurs et modes
    api/                     routes HTTP et WebSocket (reprises de Multicam, adaptées)
  opt/minicam/native/        Halide : rendu de l'aperçu (develop_gen.cpp), détecteur de traînées (streakprep_gen.cpp), rendu des vidéos de nuit (render_gen.cpp) ; encodeur matériel aw_venc.c ; build.sh
  opt/minicam/web/           interface web de Multicam (adaptée : page Système, balance des blancs)
  opt/minicam/allsky/        moteur AllskyStudio (copie de allsky_app.py)
  opt/minicam/npu/           modèles pour le NPU (StreakNet, débruiteurs, retrait des étoiles) et gradnet.onnx (CPU)
driver/install.sh            installe tous les drivers (DKMS) et les overlays (désactivés)
driver/imx327/               imx327_mipi + imx462_mipi + en-têtes du VIN (bsp/)
driver/starvis2/             imx585_mipi, imx678_mipi, imx662_mipi (code commun starvis2_mipi.c)
driver/imx477/               imx477_mipi (caméra HQ)
overlay/                     overlays device tree des capteurs, install.sh (IMX327), select-sensor.sh
network/multicam-ap/         point d'accès MULTICAM (hostapd + dnsmasq) + install.sh
tools/rawcap/                capture RAW → FITS en ligne de commande (diagnostic)
```

---

## Installation

Toutes les commandes se lancent **sur la carte** (SSH), en root sauf
indication contraire. Copier d'abord ce dépôt sur la carte (`git clone` ou
`scp -r`).

### 1. Système

Radxa Debian 13 (trixie) CLI pour la Cubie A7S, puis le kernel BSP `-5`
(le `-1` de l'image reste installé comme secours) :

```sh
apt-get update
apt-get install -y linux-image-6.6.98-5-aw2511 linux-headers-6.6.98-5-aw2511
apt-get install -y --no-install-recommends dkms cpp device-tree-compiler \
    hostapd dnsmasq-base \
    python3-fastapi python3-uvicorn python3-websockets python3-opencv python3-numpy libzstd1 \
    libhalide19-dev
```

`libhalide19-dev` est facultatif (aperçu plus léger). Après le changement
de kernel : `systemctl poweroff`, couper puis remettre l'alimentation
(voir Pièges), et vérifier `uname -r`.

### 2. Drivers des capteurs

```sh
sh driver/install.sh
```

Trois paquets DKMS (reconstruits à chaque nouveau kernel) : `imx327-mipi`
(IMX327, IMX462), `starvis2-mipi` (IMX585, IMX678, IMX662) et `imx477-mipi`.
Les overlays des capteurs sont installés désactivés
(`/boot/dtbo/cubie-a7s-<capteur>.dtbo.disabled`) ; un driver n'est chargé que
si l'overlay actif le nomme. Puis arrêt et cycle d'alimentation : **ne jamais
recharger un module de capteur à chaud**.

### 3. Overlay

```sh
sh overlay/install.sh
```

Compile `cubie-a7s-imx327.dtso` vers `/boot/dtbo/cubie-a7s-imx327.dtbo` et
régénère `/boot/extlinux/extlinux.conf`. Brancher la nappe carte éteinte,
puis démarrer. Pour un autre capteur (après l'étape 2) :
`sh overlay/select-sensor.sh imx477` (ou depuis la page Système), puis arrêt
et cycle d'alimentation. Vérification :

```sh
dmesg | grep "IMX327 probe"      # reg 0x319a/0x319b = 0x07d0
ls /dev/video0
```

### 4. Point d'accès Wi-Fi (facultatif)

```sh
sh network/multicam-ap/install.sh
```

Point d'accès `MULTICAM` (mot de passe `multicam`), carte en 192.168.4.1,
DHCP de .10 à .100, démarré au boot. `wlan0` est retiré de NetworkManager.
Pour revenir en client d'une box : `systemctl disable --now multicam-ap
multicam-dhcp` et supprimer `/etc/NetworkManager/conf.d/90-multicam-ap.conf`.

### 5. Multicam

```sh
sh app/install.sh
```

Installe le code dans `/opt/minicam` (photos dans `/photos`, état dans
`/var/lib/minicam`), installe la bibliothèque Cedarc 2.0 si le dépôt Radxa la
propose, compile le rendu Halide si `libhalide19-dev` est présent (et
l'encodeur `aw_venc` si Cedarc est là), installe les droits limités (règles
udev des LED et de l'encodeur) et active le service `minicam-api`.
La même commande sert aux mises à jour.

Droits accordés sans mot de passe à l'utilisateur `radxa`, et **seulement
ceux-là** (`/etc/sudoers.d/minicam`) : `systemctl poweroff`,
`/usr/local/sbin/minicam-settime` (mise à l'heure depuis le navigateur,
n'accepte qu'un nombre de secondes) et `/usr/local/sbin/minicam-select-sensor`
(choix du capteur, n'accepte que les noms de capteurs connus). Les LED passent par une règle udev
(groupe `video`).

### Outil de diagnostic

```sh
cc -O2 -Wall -o /usr/local/bin/rawcap tools/rawcap/rawcap.c
systemctl stop minicam-api           # rawcap a besoin de /dev/video0
rawcap -n 20 -k 5 -t 0.01 -g 0 -F none        # 20 images 1080p, pose 10 ms, gain 0
rawcap -W 1920 -H 540 -r 1000 -n 100 -F none  # mode 540p à sa cadence maximale
```

Les en-têtes `linux/videodev2.h` viennent de `linux-libc-dev` 6.6.98-5 du
dépôt Radxa (le 6.6.98-1 de l'image est vide).

---

## Utilisation

- Se connecter au Wi-Fi **MULTICAM** puis ouvrir **http://192.168.4.1:8000**
  (ou l'adresse Ethernet de la carte, port 8000).
- Page principale : aperçu, pose, gain, mode, balance des blancs, photos,
  timelapse, page Système.
- **Lucky Stack** et **Live Stack** : depuis le menu ; le flux RAW
  (`/ws/raw`) part de la carte. Pour un débit Wi-Fi limité, choisir un ROI
  et la « Présélection » (la carte n'envoie que les images les plus nettes).
- **Suivre la planète** (page Lucky Stack, sous « Zone capteur ») : dans un
  crop ou une zone tracée, quand le disque s'écarte du centre (zone morte de
  8 % de la fenêtre, 16 à 40 px, 3 mesures à 10 Hz), la carte déplace la
  fenêtre du capteur pour le rattraper, sans couper le flux
  (`camera/crop_tracker.py`, repris de Rpicamera3). Les images prises pendant
  un déplacement ne sont ni envoyées ni enregistrées en SER. Pas de suivi
  d'un objet plus grand que la fenêtre (Lune, Soleil). Si l'orientation de
  l'image inverse le sens d'un axe, il est retourné après le premier
  déplacement. Coupé par les autres pages.
- **Enregistrement SER** : section du même nom dans la page Lucky Stack, au
  mode et au ROI choisis. Avant de lancer, la page estime ce que la carte peut
  tenir à la cadence du moment (par exemple 640×480 en 8 bits à 125 i/s :
  continu ; 1080p en 16 bits à 60 i/s : ~17 s puis ~17 i/s). Fichiers dans la
  galerie (vignette, téléchargement).
- Service : `systemctl status minicam-api`, journaux :
  `journalctl -u minicam-api -f`.

---

## Mesures

Sur la carte, IMX327 en RAW 12 bits :

| Mesure | Valeur |
|---|---|
| Cadences 1080p / 540p / 480p (891 Mb/s) | 60,0 / 112,5 / 125,0 i/s, 0 image perdue (2 × 2000 en 540p) |
| Mires du capteur à 891 Mb/s | reçues au bit près |
| Cadences à 445,5 Mb/s | 30,0 / 56,2 / 62,5 i/s |
| Poses | exactes de 0,1 s à 115 s |
| Noir, bruit de lecture (gain 0) | 240,4 ; 0,9 niveau |
| Capture V4L2 en Python (USERPTR) | 16 % d'un cœur à 60 i/s en 1080p en copiant toutes les images, 0 perte |
| Copie d'une image 1080p | 0,7 ms en USERPTR, 5,9 ms depuis un tampon MMAP (non caché) |
| Aperçu : rendu 1080p pleine résolution | 23 ms (tables + dématriçage OpenCV) ; demi-résolution Halide (ancien aperçu) 1,6–3,6 ms |
| Aperçu : JPEG 960×540 / 1920×1080 | 6 ms / 21–34 ms |
| Service avec la page ouverte / sans client | 75 % / 0 % d'un cœur avec l'aperçu pleine résolution (41 % en demi-résolution) |
| Présélection Lucky, 25 % gardées | toutes les images analysées : 1080p plein champ 60 i/s (111 % d'un cœur), 480p ROI 640×480 125 i/s (~85 %) |
| SD (écriture soutenue, SanDisk 117 Go) | ~72 Mo/s pendant un enregistrement SER |
| SER 640×480 8 bits, 125 i/s, 20 s | 2 499 images, 0 perdue |
| SER 1080p 16 bits, 60 i/s, 40 s | 60 i/s pendant ~17 s (727 images en RAM), puis ~17 i/s ; 5,8 Go |
| Point d'accès, téléphone Wi-Fi 6 | HE-MCS 11, jusqu'à 600 Mb/s |

---

## Pièges connus et règles de manipulation

- **Pas de redémarrage logiciel.** Après `reboot`, boot0 ne parle plus à la
  carte SD (`mmc 0 cmd 8 timeout`) et la carte reste muette. Toujours
  `systemctl poweroff` (ou « Éteindre » dans la page), attendre l'extinction
  de la LED, couper puis remettre l'alimentation. Couper/rallumer la SD et
  remettre ses broches à 3,3 V avant le reboot ne suffit pas : c'est l'état
  « à chaud » du SoC lu par boot0.
- **Ne jamais recharger `imx327_mipi` à chaud** (`modprobe -r` /
  `modprobe`) tant que `vin_v4l2` est chargé : la carte se bloque, et le
  module installé juste avant peut être perdu. Après une installation
  DKMS : `sync`, arrêt, cycle d'alimentation.
- **I2C du capteur et intensité des broches** : l'overlay met PE3/PE4
  (TWI3) en `drive-strength = <40>`. À la valeur reprise de Radxa (10, soit
  le niveau 0), l'adaptateur de niveaux de la nappe ne voit jamais de niveau
  bas valide et le capteur ne répond pas. TWI3 à 400 kHz en mode `drv`.
- **Adaptateur USB-série** : sa ligne TX alimente la carte quand celle-ci
  est éteinte (carte SD bloquée dans boot0, I2C caméra perturbé). Le
  débrancher pendant les coupures, le brancher seulement carte démarrée. Pour
  lire la console sans risque, il suffit de relier GND et le RX de
  l'adaptateur au TX de la carte (115200 bauds).
- **Nappe caméra** : pas de 0,3 mm, verrou à clapet peu visible. L'insérer
  bien droite, contacts vers le bas ; une insertion de biais a déjà empêché
  la carte de démarrer.
- **Refroidissement** : sans dissipateur bien fixé, ~70 °C au repos, au-delà
  du seuil de bridage (60 °C).
- **`pkill -f motif`** dans une commande SSH qui contient le motif tue sa
  propre session : écrire `pkill -f "[m]inicam"`.

---

## Limites et chantiers

- **Mode 720p** : 1920×720 (~86 i/s à 891 Mb/s), recadré à 1280 par
  Multicam.
- **Copie des images en 1080p à 60 i/s** : la copie de 4 Mo depuis la
  mémoire DMA non cachée prend ~16 ms ; environ 1 image sur 150 perdue
  quand chaque image est copiée (540p et 480p tiennent).
- **Centrer les bandes 540p/480p** sur le capteur : le décalage vertical de
  fenêtre (WINPV) n'agit qu'en mode fenêtre (WINMODE_CROP), réputé sans effet
  sur l'IMX327 ; jamais essayé.
- **Redémarrage logiciel** : test décisif non fait (retirer les modes UHS de
  la SD dans le device tree de base).
- **IMX462, IMX662** : à essayer sur la carte.
- **IMX678** : bandes horizontales à gain élevé (alimentation du module à refaire), continuité du signal à la bascule HCG et binné rapide à mesurer sous lumière continue.
- **IMX585** : bruit de lecture LCG/HCG et dynamique ClearHDR à mesurer dans
  le noir ; nombre d'images de transition du déplacement de fenêtre (avec un
  objectif) ; nappe : un contact mal engagé côté module donne une voie MIPI
  qui reste en LP-11/erreur (aucune image).
- **IMX477** : linéarité de la pose vérifiée (×¼, ×2) ; poses longues et gain
  numérique à mesurer.
- **Allsky** : essai sur le ciel avec la carte (modèles validés sur le NPU
  et sur des nuits enregistrées par un Pi Zero 2 W) ; classifieur des
  traînées (satellite / avion / météore) à apprendre ; plus de nuits (fisheye,
  autres poses) pour réapprendre les deux modèles.
- **Guidage par le M8S** : chaîne vérifiée le 18/11/2026 (sous le ciel : à
  faire). Le M8S rejoint le point d'accès `MULTICAM` en Wi-Fi (192.168.4.2) ;
  page Guidage, « Caméra guide » = autre carte 192.168.4.2. L'A7S relaie son
  port 8080 vers le M8S et 8001 vers la caméra guide (relayée par le M8S),
  règles posées par `/usr/local/sbin/minicam-guide-relay` (seule commande
  autorisée par sudo, paquet `nftables`). La mise à l'heure de la page passe
  à la caméra guide puis au M8S (et à la monture). Point d'accès sur le
  canal 149 : sur le 36, le bloc 36–48 partagé avec une box sur le canal 48
  faisait tomber le M8S (puce BCM4335) à 0,6–2 Mo/s, contre 12 Mo/s sur le
  149 (en France, bande à 25 mW).
- **Multicam A7S en caméra de guidage** (14/12/2026, sans monture ni ciel :
  à essayer sur la nouvelle carte) : un seul programme, deux rôles choisis
  dans la page Système (`minicam-role`, sudo).
  - *Caméra principale* : comme avant, point d'accès `MULTICAM` ; page
    Guidage, « Caméra guide » = cette carte, **M8S (192.168.4.2)**, **Multicam
    A7S de guidage (192.168.4.3)** ou une autre adresse (même relais 8080 /
    8001).
  - *Caméra de guidage* : le guideur du M8S (`m8s-ctrl`, commit `f2f7e62`,
    copié dans `app/opt/minicam/guider/`, même API) tourne dans le service
    `minicam-guider` (port 8080) : OnStep en USB série (FYSETC E4 `ch341`
    `/dev/ttyUSB*`, OnStep Pro V5 `cdc-acm` `/dev/ttyACM*`, port et débit
    détectés, EQ ou ALT-AZ lu sur `:GU#`, une calibration par famille),
    trames de la caméra de cette carte lues en boucle locale
    (`/guide/frame`, 0,14 s en 1080p), plate solving par **Skyshot** au lieu
    d'ASTAP (échelle tirée de la focale guide, puis position de la monture ;
    sinon échelle seule, puis aveugle), état dans `/var/lib/minicam/guider`.
    Wi-Fi (`minicam-guide-wifi`) : client de `MULTICAM` en 192.168.4.3 ; sans
    lui au bout d'une minute, point d'accès `MULTICAM-GUIDE` (192.168.5.1,
    même mot de passe), et nouvel essai de `MULTICAM` toutes les 2 min tant
    qu'aucun téléphone n'y est connecté.
  - Vérifié sur la carte actuelle (rôle laissé « principale ») : guideur
    démarré, absence de monture signalée, plate solve de bout en bout
    (trame, préparation, Skyshot), calibration et guidage en ciel simulé.
    `/guide/frame` de l'A7S livrait des pixels 16 bits sous des en-têtes de
    RAW packé : en-tête `X-Format: u16le` ajouté, compris par le guideur.
    Pas encore essayés : liaison série avec l'E4 et la Pro V5, Wi-Fi client et
    point d'accès de secours, guidage sous le ciel.
  - *Mise en station polaire* (onglet « Polaire » de la page Guidage de la
    caméra principale, relais 8080 ; pas avec le M8S) : portée de
    Rpicamera3 (`polar_align.py` inchangé, `guider/polar.py`). Monture
    équatoriale ou table équatoriale, 3 à 6 poses entre lesquelles l'axe AD
    tourne (seul par OnStep, boucle fermée sur l'AD lue, ou à la raquette) ;
    chaque pose est une trame de la caméra guide résolue par Skyshot, ramenée
    aux coordonnées de la date (pôle vrai). L'axe du cercle décrit donne
    l'écart en hauteur et en azimut (carte du pôle) ; puis réglage sur
    l'image : suivi coupé, plate solving en boucle, flèches et cible sur
    l'image annotée, rotation des vis mesurée sur le déplacement du champ ;
    GoTo Polaire si le champ s'y prête mal. Lieu lu sur la monture
    (`:Gt#`/`:Gg#`), sinon celui des réglages. Pas de réglage par IMU (l'A7S
    n'en a pas). Exclusion mutuelle avec le guidage, l'alignement et la
    mesure des axes. Vérifié sans ciel : erreur simulée de +20′/−12′
    retrouvée exactement (3 et 5 poses), WCS Skyshot identique à astropy à
    3″ près, API de bout en bout (poses non résolues en intérieur, absence
    de monture signalée).
  - Installation de la carte de guidage : comme une caméra principale
    (`network/multicam-ap/install.sh` puis `app/install.sh`, index Skyshot
    par `minicam-platesolve-index`), puis rôle « Caméra de guidage » dans
    la page Système.

---

## Origine et licences

- Application : copie de **Multicam** (`remis-astr/Multicam`, commit
  `b2f71cd`, dossier `opt/minicam` et service `minicam-api`), puis portage.
  `app/opt/minicam/allsky/allsky_app.py` : copie d'AllskyStudio
  (`remis-astr/AllskyStudio`, commit `ca95a57`).
  Le détail pas à pas (un commit par étape, mesures et essais) est dans le
  dépôt de travail du projet Cubie A7S.
- Driver `imx327_mipi` : GPL-2.0-or-later. Écrit pour le VIN Allwinner à
  partir de l'`imx219.c` de Radxa (cadre du VIN, API 6.6), du `imx290.c`
  mainline tel que patché pour Multicam (registres, modes 540p/480p) et de
  l'`imx307_mipi.c` d'Allwinner (timing 2 voies à 445,5 Mb/s). En-têtes du
  VIN dans `driver/imx327/bsp/` : sous-ensemble de `radxa/allwinner-bsp`
  (branche `cubie-aiot-v1.5.0`, commit `6d5e93b`, GPL-2.0), absents des
  paquets `linux-headers-*-aw2511`. Drivers `starvis2` et `imx477` : même
  cadre ; tables de registres extraites par `extract_tables.py` des drivers
  Raspberry Pi utilisés par Multicam (GPL-2.0) : `will127534/imx585-v4l2-driver`
  et ses équivalents IMX678/IMX662 (Will Whang), `imx477.c` de
  `raspberrypi/linux` avec les modes de recadrage de Multicam.
- `fzstd` (décompression zstd dans le navigateur) : voir
  `app/opt/minicam/web/LICENSE-fzstd`.
- Plate solving : **Skyshot Solver** (Apache-2.0, `ashtree74/skyshot-solver`, commit
  `76f01812`), compilé par `app/install.sh` depuis `app/opt/minicam/native/platesolve`.
  Son index appris (≈ 850 Mo) est sous licence **non commerciale** : il n'est pas
  dans ce dépôt, `minicam-platesolve-index` le télécharge sur la carte.
- Lignes et noms des constellations : **d3-celestial** (Olaf Frohn, BSD-3-Clause),
  voir `app/opt/minicam/allsky/LICENSE-d3-celestial`.
- Vignettes du catalogue GoTo : Wikimedia Commons, auteur et licence
  affichés dans l'application.
