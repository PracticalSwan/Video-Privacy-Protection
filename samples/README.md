# Local sample assets

## B02 detector smoke fixture

- File: `samples/raw/b02_nasa_sts135.jpg` (ignored raw media; do not include automatically in the submission).
- Source: [STS-135 Official Crew Photo](https://commons.wikimedia.org/wiki/File:STS-135_Official_Crew_Photo.jpg), NASA / Robert Markowitz, 11 February 2011, NASA photo ID STS135-S-002. Wikimedia Commons identifies this NASA-created photograph as public domain in the United States. NASA insignia restrictions and no implied endorsement still apply.
- Original image: 8956 x 7165 pixels, 5,402,797 bytes. SHA-256: `d7c69f624e79f411089cc7dd2f3a3eb78ff30ab9b41f5f822d4569b7645020bc`.
- Used locally only for person/face detector smoke tests; resized to 1280 x 1024 for inference. Four visible people, frontal faces. Not a representative evaluation dataset or evidence of generalized accuracy.
- Additional synthetic all-black frames/ROIs test the no-detection path; a 1 x 1 black ROI tests tiny input.

To reproduce on a fresh copy, from the project root in PowerShell:

```powershell
New-Item -ItemType Directory -Force -Path samples/raw | Out-Null
curl.exe --fail --location --output samples/raw/b02_nasa_sts135.jpg https://upload.wikimedia.org/wikipedia/commons/1/19/STS-135_Official_Crew_Photo.jpg
Get-FileHash samples/raw/b02_nasa_sts135.jpg -Algorithm SHA256
```

Compare the digest above before running `tests/test_detector.py`. If the file is missing the real-photo tests skip explicitly; that is not a completed B02 inference verification. The NASA direct media endpoint returned HTTP 403 during acquisition; the exact Wikimedia original was used instead.

## B03 pose and region smoke fixtures

All three additional photographs are NASA-created works identified as public domain in the United States on their Wikimedia Commons source pages. They are for local educational testing; retain attribution and comply with NASA media-use restrictions. They are not representative benchmarks. Store only in ignored `samples/raw/` and do not automatically distribute raw media.

| Local file | Source page | Original dimensions / SHA-256 |
|---|---|---|
| `b03_vr_training.jpg` | [STS-132 Good Reisman use VR Lab](https://commons.wikimedia.org/wiki/File:STS-132_Good_Reisman_use_vr_Lab.jpg) | 5120 x 3407; `571b16e62636ed1cf51bf8600094a534d3a6f08138da496cb14e107da84852b1` |
| `b03_crew_training.jpg` | [STS-118 Crew at a training session](https://commons.wikimedia.org/wiki/File:STS-118_Crew_at_a_training_session.jpg) | 2656 x 1888; `0aaa323444c37fad5637876d24c44bda7b9c557fdcfff1b6ce86d33290fab715` |
| `b03_back_facing.jpg` | [Mission Operations Control Room during Apollo 13](https://commons.wikimedia.org/wiki/File:Mission_Operations_Control_Room_during_Apollo_13.jpg) | 2954 x 2172; `bc712517c9cdb9ffa838ece603efbe2d9ffc2da0922cb4b3184934b16fd7575b` |

From project root, in PowerShell (on a fresh copy without these assets):

```powershell
New-Item -ItemType Directory -Force -Path samples/raw | Out-Null
curl.exe --fail --location --output samples/raw/b03_vr_training.jpg https://upload.wikimedia.org/wikipedia/commons/e/e5/STS-132_Good_Reisman_use_vr_Lab.jpg
curl.exe --fail --location --output samples/raw/b03_crew_training.jpg https://upload.wikimedia.org/wikipedia/commons/5/55/STS-118_Crew_at_a_training_session.jpg
curl.exe --fail --location --output samples/raw/b03_back_facing.jpg https://upload.wikimedia.org/wikipedia/commons/e/ec/Mission_Operations_Control_Room_during_Apollo_13.jpg
Get-FileHash samples/raw/b03_*.jpg -Algorithm SHA256
```

Resize each photograph to width 1280 preserving aspect ratio; the cropped fixture is `frontal[110:810, 100:1200]` from the resized B02 photo. Tests also process a synthetic black frame. Five actual comparison images are in `screenshots/b03_*_comparison.jpg`. Green boxes indicate face-derived regions; amber indicates fallback. Diagnostic middle panels and original left panels are not anonymized outputs; only the right panel shows blur. Do not use the comparison files as privacy-protected deliverables. Before encoding, tests verify exact exterior pixels. Screenshots are JPEG inspection evidence, not pixel-exact metric inputs.

## B04 real moving-footage smoke fixture

Source: NASA's SpaceX Crew-1: Astronauts Suit Up for Launch, [Wikimedia Commons source and licensing](https://commons.wikimedia.org/wiki/File:NASA%27s_SpaceX_Crew-1-_Astronauts_Suit_Up_for_Launch_8B404g4vgEE.webm). The Commons page identifies the NASA Kennedy Space Center work (15 November 2020) as public domain in the United States and records a reviewed Creative Commons license. See [NASA media guidelines](https://www.nasa.gov/nasa-brand-center/images-and-media/); no endorsement implied.

- Original WebM: `samples/raw/b04_crew1.webm` (20,861,083 bytes), SHA-256 `aea2db9d286d3415ed426d9c9b152dc26c114345c7ca0b1c6b1c9bfc6b102f03`.
- Derived clip `samples/raw/b04_crew1_cfr.mp4`: 24–26 seconds of the original footage, explicitly normalized during fixture preparation to 640x360, 12 FPS, 24 frames, H.264/yuv420p, silent. SHA-256 `d00b3cb86116425c6f21b410fa76371364ddcbf174b060113bbaacf0f4bd31c4` on FFmpeg 9.0.1. All 23 consecutive frame pairs differ; this is actual moving footage, not an animated still. Fixture normalization is not part of process_video; it preserves the derived input as-is.
- Verified processed output: `outputs/b04_crew1_processed.mp4` (179,818 bytes), SHA-256 `a0b068c845095f058866dace1cf8ae44bf6e7bd25ba722032f6fb12f8f518ebe`. Comparison at frames 1, 13, 24: `screenshots/b04_crew1_video_comparison.jpg`. Some occluded/bent people have missed regions; this is pipeline evidence, not guaranteed privacy.

Reproduce on the same FFmpeg build (fresh files):

```powershell
New-Item -ItemType Directory -Force -Path samples/raw | Out-Null
curl.exe --fail --location --output samples/raw/b04_crew1.webm https://upload.wikimedia.org/wikipedia/commons/3/3a/NASA%27s_SpaceX_Crew-1-_Astronauts_Suit_Up_for_Launch_8B404g4vgEE.webm
ffmpeg -v error -n -ss 24 -i samples/raw/b04_crew1.webm -t 2 -vf scale=640:360,fps=12 -an -c:v libx264 -pix_fmt yuv420p -movflags +faststart samples/raw/b04_crew1_cfr.mp4
Get-FileHash samples/raw/b04_crew1.webm,samples/raw/b04_crew1_cfr.mp4 -Algorithm SHA256
```

Original and derived hashes are for the recorded exact fixture. Encoded derivative bytes may vary across FFmpeg builds; validate provenance and properties if reproducing on another build. The real-model test uses the recorded fixture digest. Raw media and outputs remain ignored; compare source licensing before B08 submission.

## B07 evaluation fixtures
Derived from the same B04 licensed source, not independent datasets. On the verified FFmpeg 9.0.1 build use the commands below on fresh paths; the existing suitup clip is reused unchanged.

```powershell
ffmpeg -v error -n -ss 3 -i samples/raw/b04_crew1.webm -t 2 -vf scale=640:360,fps=12 -an -c:v libx264 -pix_fmt yuv420p -movflags +faststart samples/raw/b07_wide.mp4
ffmpeg -v error -n -ss 12 -i samples/raw/b04_crew1.webm -t 2 -vf scale=640:360,fps=12 -an -c:v libx264 -pix_fmt yuv420p -movflags +faststart samples/raw/b07_close.mp4
ffmpeg -v error -n -ss 39 -i samples/raw/b04_crew1.webm -t 2 -vf scale=640:360,fps=12,eq=brightness=-0.20 -an -c:v libx264 -pix_fmt yuv420p -movflags +faststart samples/raw/b07_dim.mp4
ffmpeg -v error -n -f lavfi -i color=c=gray:size=640x360:rate=12:duration=1 -an -c:v libx264 -pix_fmt yuv420p samples/raw/b07_no_person.mp4
.\.venv\Scripts\python.exe tests/evaluate_video.py --output-dir outputs/b07_repeat --comparisons
```

Raw video is stored only under ignored samples/raw/. Annotations fixed before inference in samples/b07_annotations.json. Five comparison screenshots contain licensed originals; private evaluation should omit --comparisons.

## Course submission media

The course submission is separate from the source repository. It includes two processed videos: samples/single_person_processed.mp4 and samples/multiple_people_nasa_processed.mp4. The results report describes both. The NASA sample is generated from the complete b04_crew1.webm source using the application; the normalized short clips above are separate evaluation fixtures.

NASA evaluation footage and comparison/UI screenshots: NASA Kennedy Space Center, 15 November 2020, [source and rights](https://commons.wikimedia.org/wiki/File:NASA%27s_SpaceX_Crew-1-_Astronauts_Suit_Up_for_Launch_8B404g4vgEE.webm). The full NASA processed video is blurred and muted without trimming or resizing. The separate evaluation fixtures use excerpts, scaling and frame-rate normalization. Original comparison panels are not anonymized; no endorsement is implied. Review processed media before sharing.
