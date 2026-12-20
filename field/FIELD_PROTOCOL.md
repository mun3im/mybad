# MyBAD-Field: field recording protocol

**Purpose:** continuous, independently annotated Malaysian recordings, made where possible **on deployment hardware**. They serve three roles:
1. **The MyBAD-Field test set:** continuous evaluation, which reviewers R2-2 and R3-1 asked for.
2. **Hard Malaysian negatives for training,** from separate sessions only.
3. **Audio for the on-device SD-card replay check** (WP-G6).

Evaluation rules: `EVALUATION_RULES.md`. Annotation: `ANNOTATION_PROTOCOL.md`.

## 1. Design (minimum viable, then grow)

| | Minimum for the revision | Target |
|---|---|---|
| Sites | 4 (forest interior, forest edge or plantation, campus or garden, roadside or residential) | 8+ |
| Sessions per site | 3: dawn chorus (06:30–08:30), midday (12:00–14:00), dusk (18:00–19:30); one in rain if possible | 6 |
| Length per session | ≥ 60 min continuous | 120 min |
| Test hours | ~12 h | 30 h+ |
| Calibration | 1 extra session, `role=calibration`, never in test metrics | 2 |

- **Spread before volume:** more sites and conditions beat longer sessions at one site.
- **Training negatives:** extra sessions recorded only for training negatives (bird-free stretches) get `role=train` and are never used in testing.

## 2. Equipment and settings

**Preferred: the deployment device** (Wio Terminal, or M5Stack Core2), recording **16 kHz, mono, 16-bit PCM WAV** to SD.
- **Not MP3:** the existing `m5_field_monitor` firmware saves MP3, and a lossy codec would reintroduce the codec differences MyBAD removes. Use or add a WAV recording mode.
- **Fixed gain, no AGC.**
- **Chunks:** if the firmware writes chunks (e.g. 10 min), keep them unrenamed; `field_tools.py ingest` joins them in filename order, so names must sort in time order.

**Also acceptable: a handheld recorder or phone,** recording WAV (44.1 or 48 kHz), with AGC, low-cut, noise reduction and "wind" filters all **off**. Converted to 16 kHz mono by `ingest`.
- **Device mix:** aim for at least half of test hours on the deployment device.
- **Side by side:** recording both at once, next to each other, is ideal. It doubles the value of a trip.

**Placement:** about 1.5 m high, away from your own movement and speech. Note the GPS position.

**During a session:**
- Don't talk.
- Log any unavoidable human noise (passing vehicle, conversation) with its time.
- **Never trim or edit recordings.**

## 3. Session log (`sessions.csv`, template in this folder)
One row per session: `session_id, site_id, site_desc, lat, lon, habitat, date, start_local, end_local, device, mic, samplerate_recorded, gain, weather, role (test|calibration|train), double (1 = second annotator), recordist, raw_dir, notes`.

`session_id` = `S<yyyymmdd>_<site>_<hhmm>`, e.g. `S20270104_FR1_0630`.

## 4. Data handling
1. Copy the SD card or recorder files unchanged to `/Volumes/Evo/MyBAD/field/raw/<session_id>/` and never edit them there.
2. Run `python3 field_tools.py ingest --sessions sessions.csv`. This writes one 16 kHz mono FLAC per session to `field/sessions/<session_id>.flac`, plus duration and SHA-256.
3. Annotation then works on those FLACs (`ANNOTATION_PROTOCOL.md`).

## 5. Ethics and permissions
- **Permits:** check site access and research permits (protected areas, plantations, campus).
- **Privacy:** recordings near people capture speech. Note where this happens. The dataset release must not contain identifiable conversations, so mark or exclude those stretches.
- **Licence:** decide the licence for field recordings before release (e.g. CC BY 4.0, the authors' own work).
