# Speechify AI Data study project

Start with a working dataset, then trace one sample back to its source.
The implementation uses Python 3.12+, NumPy and the standard library. Tests use pytest.

## First run

From this checkout with the project environment active, point Python at this
copy of src even if another checkout has been installed in editable mode.

```sh
export PYTHONPATH="$PWD/src"
python -m pytest -q
python demo.py
python -m pipeline.runner demo-output/episodes.jsonl demo-output/dataset
```

The second command tests the pipeline. The third creates demo-output once.
If the folder already exists, skip that command. The fourth rebuilds and compares
all saved files. For changed inputs use a new output path. The demo has two
artificial episodes with two tones and a pause each. Read dataset/rejections.jsonl
first, then manifest.jsonl and stats.json. Expect four clips and two rejected
pauses. The total is slightly under four seconds because trimming removes some
edge samples. Audio labels in this demo describe tones. They are not transcripts
for training a speech model.

## Reading order

For the workflow, start with `build()` in [runner.py](src/pipeline/runner.py).
Read `_generate()` next to see how a dataset is assembled, then `_process_episodes()`
to follow one recording. The snapshot verification helpers below them only matter
when the output directory already exists.

To trace one cue, follow these calls:

1. `read_wav()` → `standardize()` converts the episode to mono at the target rate (16 kHz by default).
2. `extract_audio_segment()` in [segmentation.py](src/pipeline/segmentation.py) locates the cue
   and returns an `AudioSegment` with its samples, episode frame positions and sample rate.
3. `validate_audio_quality()` checks the original segment before trimming or changing gain.
4. `remove_leading_and_trailing_silence()` trims the edges. `_process_episodes()` rejects
   the clip if too little audio remains.
5. `clean_transcript()` cleans the text. `validate_speech_rate()` checks words per minute
   using the trimmed duration, so quiet padding doesn't make speech seem slower.
6. `normalize_amplitude()` adjusts the accepted audio. `build_clip_source_metadata()`
   records the cleaned transcript and trimmed frame positions.
7. `build_clip_record()` computes the source ID and exported audio hash. `_process_episodes()`
   calls `ClipRegistry.register()` in [deduplication.py](src/pipeline/deduplication.py)
   to select one source per waveform. Repeated source IDs are rejected immediately.
8. `save_clip()` writes a new waveform. If a later source wins for the same audio,
   `rename_clip()` moves the existing WAV instead of rewriting it. Both operations live in
   [dataset.py](src/pipeline/dataset.py).
9. After all episodes, `registry.duplicate_rejections()` compares losing transcripts with
   the final winners. `assign_dataset_splits()` in [splitting.py](src/pipeline/splitting.py)
   selects evaluation groups and builds the manifest in clip ID order.

Look up the shared types in [domain.py](src/pipeline/domain.py) and the quality
thresholds in [config.py](src/pipeline/config.py). Within each processing module,
read the main operation first and follow its calls down to the supporting functions.

### Exercises

For each row, read the test first. Predict the output before reading the
implementation. Run an individual file with python -m pytest -q tests/test_ingestion.py.

| Exercise | Implementation under src/pipeline | Tests under tests | Debugging question |
|---|---|---|---|
| 1 | ingestion.py and utils/audio.py | test_ingestion.py, test_real_speech.py, utils/test_audio.py | Does the byte count match `frame_count × channel_count × bytes_per_sample`? |
| 2 | standardization.py | test_standardization.py | Does converting 48 kHz to 16 kHz preserve the tone and suppress energy above 8 kHz? |
| 3 | segmentation.py | test_segmentation.py | Do adjacent clips reconstruct the source without a repeated sample? |
| 4 | quality.py | test_quality.py | Can a loud clip contain a long quiet interval? |
| 5 | preprocessing.py | test_preprocessing.py | What would gain hide if applied before filtering? |
| 6 | transcripts.py | test_transcripts.py | Should the speech rate use the original or trimmed duration? |
| 7 | deduplication.py and dataset.py | test_deduplication.py, test_dataset.py | Can two source IDs produce the same saved PCM? |
| 8 | splitting.py | test_splitting.py | Can one speaker occur in two episodes? |
| 9 | runner.py | test_runner.py | If the middle cue is rejected, which text belongs to the last file? |
| 10 | Separate speechify-mock repository | test_export.py | Start on practice and compare with solution afterwards. |

## Try real speech

The optional check uses the public English example from
[SpeechRecognition](https://github.com/Uberi/speech_recognition/tree/master/examples).
Tests never download files. Point ENGLISH_WAV to this specific recording.

```sh
curl -fL https://raw.githubusercontent.com/Uberi/speech_recognition/master/examples/english.wav -o /tmp/speechify-english.wav
ENGLISH_WAV=/tmp/speechify-english.wav python -m pytest -q tests/test_real_speech.py
```

Expected values are 121052 mono PCM16 frames at 44100 Hz, about 2.745 seconds.
Verify the reference file if those change. The WAV is not bundled.

## Process your own recordings

Supply one JSON object per line. Audio paths are relative to the input file.
Use seconds relative to the episode, unique episode IDs and consistent speaker IDs.

```json
{"id":"ep01","path":"speech.wav","cues":[{"start":0.0,"end":1.25,"text":"Good morning","speaker":"sam"}]}
```

```sh
python -m pipeline.runner episodes.jsonl run-01 --group-by speaker
```

Output defaults to 16 kHz. To build at 24 kHz, pass `--target-sample-rate 24000`
on the command line or `audio_config=AudioConfig(target_sample_rate=24000)` to
`build()` in Python. Import `AudioConfig` from `pipeline.config`.

Speech rate defaults to 30–350 words per minute, inclusive, using the trimmed
clip duration. To change the range, import `SpeechRateLimits` from `pipeline.config`
and pass `speech_rate_limits=SpeechRateLimits(min_wpm=60, max_wpm=250)` to `build()`.

The manifest stores original cue times in seconds and trimmed half-open frame
offsets at the output `sample_rate`. The `frames` field counts output frames,
so `frames / sample_rate` is the clip duration in seconds. `source_channels` and
`source_bytes_per_sample` describe the original WAV, not the exported clip.
Clip paths are relative to the output directory.

By default, `build()` targets 20% of episodes for evaluation with seed 42.
To customize the split, import `SplitConfig` from `pipeline.config` and pass
`split_config=SplitConfig(group_by="speaker", evaluation_fraction=0.25, seed=17)`
to `build()`. Use `group_by="speaker"` alone if only the grouping needs to change.
Only the selected key is isolated. The fraction applies to groups, not clips or
seconds. A single group stays in training. With two or more groups, each split
gets at least one group.

Every line in `rejections.jsonl` contains `episode`, `cue`, `reasons`, and `detail`.
`cue` is the zero-based cue index or `null` when the entire episode failed.
`reasons` is always an array because a clip can fail several checks. `detail`
contains extra diagnostic text when available and is `null` otherwise.
Rejections are counted before logging. Audio duplicates and text conflicts are
logged last, once all winners are known. If logging fails, the build warns,
discards the partial log when possible, and continues. `stats.json` still has
the full `rejected` count and marks `rejection_log_complete` as `false`.

Rebuilds compare complete logs regardless of line order. Changed, missing, or
repeated records still cause a conflict. If a log is incomplete, the build
still checks the clips, manifest and counts, and never overwrites the original
snapshot. Use a new output path to regenerate an incomplete report.

## Assumptions to challenge

- The WAV reader handles uncompressed integer PCM at 8, 16, 24 and 32 bits.
  It derives channels from metadata. The earlier writer helper guesses the
  time axis from shape, so avoid ambiguous or extremely short stereo arrays.
- The resampler uses bounded batches of windowed sinc weights. It is a teaching
  implementation. Episodes are processed in input order, one recording at a time.
  Episode IDs and clip metadata stay in memory across episodes. A rerun needs
  space for a second output copy and, if the rejection logs differ, a temporary
  SQLite index to compare them without keeping the logs in memory.
- Quality thresholds and the English 30–350 words/minute rule are illustrative.
  Silence is the longest consecutive run below the sample threshold. Clipping
  is a near-full-scale heuristic measured after mixing and resampling, so it can
  miss damage in individual source channels. Tune on labeled data.
- Overlapping cues are permitted. The pipeline removes leading and trailing
  samples at or below the quiet threshold so padding does not artificially lower
  the calculated speech rate. It preserves internal pauses and does not remove
  background noise. The runner uses peak normalization. RMS is available separately.
- For identical exported PCM, the smallest stable clip ID wins regardless of
  episode order. Repeated clip IDs are rejected as `duplicate_id`. Other copies
  are compared with the final winner's text: `duplicate_audio` if it matches,
  `conflicting_text` otherwise. Inspect conflicts before training. Near-duplicates
  and overlapping speech require separate detection.
- Invalid WAVs and rejected cues are logged. Invalid input JSON/schema, duplicate
  episode IDs, missing split identities and failures writing required outputs
  (clips, manifest and stats) stop the build.
  Each read failure counts as one rejection, regardless of cue count.
