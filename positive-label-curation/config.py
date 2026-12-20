#!/usr/bin/env python3
"""
config.py

Centralized configuration for MyBAD dataset pipeline (Malaysian species, non-ND licences).
All Stage*.py scripts should import settings from this file.
"""

import os

# ========== DATASET DIRECTORIES ==========
# Working directory for MyBAD development (decided 2026-12-19). All stages write here.
DATASET_ROOT = "/Volumes/Evo/MyBAD"
# Frozen preliminary snapshot (Stage 1 of 2026-12-06, Stages 1-3, 16 kHz). Reference only:
# no stage reads from or writes to it unless explicitly pointed there.
V0_ROOT = "/Volumes/Evo/MYBAD_v0"
FLAC_OUTPUT_DIR = os.path.join(DATASET_ROOT, "flacs")
METADATA_DIR = os.path.join(DATASET_ROOT, "metadata")  # All CSVs and reports

# Stage5 & Stage6 directories
POSITIVE_STAGING_DIR = os.path.join(DATASET_ROOT, "positive_staging")  # Stage5 WAV extraction
POSITIVE_FINAL_DIR = os.path.join(DATASET_ROOT, "positive")  # Stage6 balanced final dataset

# ========== PIPELINE CSV FLOW ==========
# Stage1 (fetch) → Stage2 (analyze) → Stage3 (download) → Stage4 (dedupe)

# Stage1: Fetch Metadata from Xeno-Canto API
STAGE1_SPECIES_CSV = os.path.join(METADATA_DIR, "Stage1out_malaysian_species.csv")  # Species scope
STAGE1_POOL_CSV = os.path.join(METADATA_DIR, "Stage1out_xc_nond_pool.csv")  # All non-ND worldwide records, tiered
STAGE1_OUTPUT_CSV = os.path.join(METADATA_DIR, "Stage1out_xc_bird_metadata.csv")  # Capped selection -> Stage3
STAGE1_RESTRICTED_CSV = os.path.join(METADATA_DIR, "Stage1out_restricted_species.csv")  # In scope but no XC download URL

# Stage2: Analyze Metadata (optional - reads Stage1 output, prints stats only)
STAGE2_INPUT_CSV = STAGE1_OUTPUT_CSV  # from Stage1

# Stage3: Download & Convert to FLAC (reads Stage1 output)
STAGE3_INPUT_CSV = STAGE1_OUTPUT_CSV  # from Stage1
STAGE3_OUTPUT_CSV = os.path.join(METADATA_DIR, "Stage3out_successful_conversions.csv")
STAGE3_FAILED_CSV = os.path.join(METADATA_DIR, "Stage3out_failed_downloads.csv")
STAGE3_LOG_CSV = os.path.join(METADATA_DIR, "Stage3_download_log.csv")

# Stage4: Deduplicate FLACs (reads Stage3 conversions)
STAGE4_INPUT_CSV = STAGE3_OUTPUT_CSV  # from Stage3
STAGE4_OUTPUT_CSV = os.path.join(METADATA_DIR, "Stage4out_unique_flacs.csv")
STAGE4_REMOVED_CSV = os.path.join(METADATA_DIR, "Stage4_removed_near_duplicates_metadata.csv")
STAGE4_REPORT_TXT = os.path.join(METADATA_DIR, "Stage4_report.txt")

# Stage5: Extract 3s WAV clips (reads Stage4 deduplicated)
STAGE5_INPUT_CSV = STAGE4_OUTPUT_CSV  # from Stage4
STAGE5_OUTPUT_CSV = os.path.join(METADATA_DIR, "Stage5out_unique_3sclips.csv")
STAGE5_WAV_DIR = POSITIVE_STAGING_DIR  # Extract to staging area

# Stage6: Balance species (reads Stage5, moves to final positive dir)
STAGE6_INPUT_CSV = STAGE5_OUTPUT_CSV  # from Stage5
STAGE6_OUTPUT_CSV = os.path.join(METADATA_DIR, "Stage6out_balanced_clips.csv")
STAGE6_STAGING_DIR = POSITIVE_STAGING_DIR  # Read from staging
STAGE6_FINAL_DIR = POSITIVE_FINAL_DIR  # Move to final positive dir
STAGE6_MAX_CLIPS = 25000  # Default balanced dataset size

# Stage7: QA Spectrograms (generates thumbnail sheets for manual review)
STAGE7_SOURCE_DIR = POSITIVE_FINAL_DIR  # Read from final positive directory
STAGE7_OUTPUT_DIR = os.path.join(DATASET_ROOT, "qa_thumbnails")  # QA output directory
STAGE7_N_SAMPLES = 500  # Number of random clips to sample
STAGE7_SEED = 42  # Random seed for reproducibility

# Stage8: Adjust Onset (interactive QA tool for correcting clip onsets)
STAGE8_QA_CSV = os.path.join(METADATA_DIR, "qa_corrections.csv")  # QA corrections CSV
STAGE8_STATE_FILE = ".stage8_state.json"  # State persistence file (local to script dir)

# Stage9: Apply QA Corrections (batch apply corrections from Stage8)
STAGE9_QA_CSV = os.path.join(METADATA_DIR, "qa_corrections.csv")  # Input: QA corrections from Stage8
STAGE9_OUTPUT_CSV = os.path.join(METADATA_DIR, "Stage9out_corrections_applied.csv")  # Output: action log
STAGE9_REPORT_TXT = os.path.join(METADATA_DIR, "Stage9_report.txt")  # Output: summary report

# Audio conversion settings
TARGET_SAMPLE_RATE = 16000  # 16kHz
TARGET_CHANNELS = 1  # mono
TARGET_FORMAT = "flac"
TARGET_SUBTYPE = "PCM_16"

# Download settings
RATE_LIMIT_DELAY = 0.1  # seconds between requests
MAX_RETRIES = 4
REQUEST_TIMEOUT = 30
CHUNK_SIZE = 1024 * 64  # 64KB
MIN_BYTES_ACCEPTED = 1024  # 1KB minimum file size
USER_AGENT = "xc_downloader/1.0 (+https://your.email@example.com)"

# Species filtering
EXCLUDE_SPECIES = [
    "Identity unknown",
    "identity unknown",
    "Unknown",
    "unknown",
    "Soundscape",
]  # Species to exclude from download/conversion

# ========== MyBAD SCOPE ==========
# Species scope: every bird taxon with at least one XC recording in this country.
# Recordings themselves may come from anywhere, selected per species in tier order
# (1 = Malaysia, 2 = region, 3 = anywhere) until MAX_RECORDINGS_PER_SPECIES is reached.
SPECIES_COUNTRY = "Malaysia"
MAX_RECORDINGS_PER_SPECIES = 100
MIN_DURATION_SEC = 3.0  # Shorter recordings are dropped before capping (Stage3 skips them anyway)

# Tier 2 region: bounding box, or ASEAN country when the recording has no coordinates
REGION_LON_MIN = 60.0
REGION_LON_MAX = 140.0
REGION_LAT_MIN = -11.0
REGION_LAT_MAX = 30.0
ASEAN_COUNTRIES = [
    "Malaysia", "Singapore", "Indonesia", "Brunei", "Thailand", "Philippines",
    "Vietnam", "Cambodia", "Laos", "Myanmar", "Timor-Leste",
]

# Licence filter: any CC licence URL containing this token (by-nc-nd, by-nd; all versions) is rejected
EXCLUDED_LICENSE_TOKEN = "-nd"

# ========== MyBAD BUILD (BUILD_PLAN.md, stages 1b-10) ==========
AUDIO_DIR = os.path.join(DATASET_ROOT, "audio")          # audio/<group_dir>/<Species>/xc<id>_<q>.<ext>
CLIPS_DIR = os.path.join(DATASET_ROOT, "clips")          # clips/{native,16k}/{pos,neg}/<group_dir>/...
RELEASE_DIR = os.path.join(DATASET_ROOT, "release")
QUEUE_DIR = os.path.join(METADATA_DIR, "queues")
ANNOTATION_LOG = os.path.join(METADATA_DIR, "pair_annotation_log.csv")

# Phase 0 (decision B1): bird metadata imported from the frozen v0 snapshot
BIRD_METADATA_CSV = os.path.join(METADATA_DIR, "v0_import", "Stage1out_xc_bird_metadata.csv")

# Non-bird negatives: XC groups fetched from every ASEAN country (Stage 1b)
# Bats left out (decided 2026-12-20): mostly ultrasonic (useless at 16 kHz) and 256 kHz WAVs that
# download very slowly.
NONBIRD_GROUPS = ["grasshoppers", "frogs", "land mammals"]
NONBIRD_COUNTRIES = ASEAN_COUNTRIES
STAGE1B_OUTPUT_CSV = os.path.join(METADATA_DIR, "Stage1bout_xc_nonbird_metadata.csv")
STAGE3B_OUTPUT_CSV = os.path.join(METADATA_DIR, "Stage3bout_downloads.csv")

# LOCKED FORMAT (decided 2026-12-20): MyBAD targets bird detection on resource-
# constrained recorders, so all audio, annotation and clips are 16 kHz mono PCM_16.
# Labels mean "a bird is audible AT 16 kHz in this 3-s window". The 3-s window
# matches BirdNET's analysis window (direct benchmarking); continuous recordings
# are processed as sliding 3-s windows.
CLIP_SAMPLE_RATE = 16000
CLIP_SECONDS = 3.0

# Non-bird download: one 3-s clip per recording, so skip downloads expected to
# exceed this size (long / very high-rate files). Ultrasonic-only recordings are
# left out of the annotation queue when their loudest 3 s at 16 kHz is below
# the annotator's digital-silence floor.
NONBIRD_MAX_EXPECTED_MB = 30
NONBIRD_MIN_LOUDEST_DBFS = -70.0

# Split (Stage 7): deterministic hash of the recordist, no seed
SPLIT_SALT = "mybad-split-v1"
SPLIT_TRAIN_PCT = 80
SPLIT_VAL_PCT = 10                                       # test = remainder

# Balance (Stage 8) and audit (Stage 9)
BALANCE_SEED = 42
AUDIT_N_NEG = 639                                        # Cochran, as for SEABAD's audit
AUDIT_N_POS = 200
AUDIT_SEED = 42

# ========== XENO-CANTO API ==========
MAX_YEAR = 2026  # Recording year <= 2026; metadata snapshot locked by 2026-12-31
MAX_UPLOAD_DATE = "2026-12-31"  # Freeze: ignore anything uploaded to XC after this date
BASE_URL = "https://xeno-canto.org/api/3/recordings"
