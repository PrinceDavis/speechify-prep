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

For each row, read the test first. Predict the output before reading the
implementation. Run an individual file with python -m pytest -q tests/test_ingestion.py.

| Exercise | Implementation under src/pipeline | Tests under tests | Debugging question |
|---|---|---|---|
| 1 | ingestion.py and utils/audio.py | test_ingestion.py, test_real_speech.py, utils/test_audio.py | Does the byte count match frames × channels × width? |
| 2 | standardization.py | test_standardization.py | Does converting 48 kHz to 16 kHz preserve the tone and suppress energy above 8 kHz? |
| 3 | segmentation.py | test_segmentation.py | Do adjacent clips reconstruct the source without a repeated sample? |
| 4 | quality.py | test_quality.py | Can a loud clip contain a long quiet interval? |
| 5 | preprocessing.py | test_preprocessing.py | What would gain hide if applied before filtering? |
| 6 | transcripts.py | test_transcripts.py | Should the speech rate use the original or trimmed duration? |
| 7 | dataset.py | test_dataset.py | Can two source IDs produce the same saved PCM? |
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

The manifest stores original cue times in seconds and trimmed half-open frame
offsets at 16000 Hz. Clip paths are relative to the output directory.
For a single group all clips stay in training. Choose episode or speaker
isolation according to the evaluation question. Only the selected key is isolated.
The 20% default is a target fraction of groups, not a duration guarantee.

## Assumptions to challenge

- The WAV reader handles uncompressed integer PCM at 8, 16, 24 and 32 bits.
  It derives channels from metadata. The earlier writer helper guesses the
  time axis from shape, so avoid ambiguous or extremely short stereo arrays.
- The resampler uses bounded batches of windowed sinc weights. It is a teaching
  implementation. A complete episode still needs to fit in memory. Clip metadata
  stays in memory across episodes. A rerun temporarily needs a second output copy.
- Quality thresholds and the English 30–350 words/minute rule are illustrative.
  Silence is the longest consecutive run below the sample threshold. Clipping
  is a near-full-scale heuristic measured after mixing and resampling, so it can
  miss damage in individual source channels. Tune on labeled data.
- Overlapping cues are permitted. Trimming changes offsets. Check speech rate
  after trimming. The runner uses peak normalization. RMS is available separately.
- Identical exported PCM is deduplicated across all episodes. First occurrence
  in sorted episode order wins. Inspect rejected conflicts before training.
  Near-duplicates and overlapping speech require separate detection.
- Invalid WAVs and rejected cues are logged. Invalid input JSON/schema, duplicate
  episode IDs, missing split identities and output errors stop the build.
  Each read failure counts as one rejection, regardless of cue count.
