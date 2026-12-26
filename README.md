# JARVIS Project 09 · Speech Recognition System

Converts short audio recordings into text using a local instance of Whisper. The input for this initial milestone is a one- or two-channel **PCM WAV** file (in integer or float format). The program converts the audio to 16 kHz mono and runs Whisper on the CPU. The start and end timestamps for each segment can be retrieved in JSON format.

## Installation

Requires Python 3.11 or newer.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[test]'
```

The Whisper Base model is already included in the project directory under `.models/base`. If the model files are missing in a new copy, run `.venv/bin/python -m app.cli prepare --model base` to download them to the local cache. Recognition is performed locally. Replace the audio file path with your own. See the [faster-whisper documentation](https://github.com/SYSTRAN/faster-whisper).

## Running Recognition on Samples

Execute the following commands from the project directory. To test a different WAV file, replace the sample path with the path to your file.

```bash
.venv/bin/python -m app.cli transcribe samples/english.wav --language en --json
.venv/bin/python -m app.cli transcribe samples/mongolian.wav --language mn --json
```

- The default language is Mongolian (`mn`). Use `--language en` for English recordings, or `--language auto` for automatic language detection.
- You can specify a model name or the path to a local CTranslate2 model directory using the `--model` argument.
- Each file must be no longer than **60 seconds** and no larger than **25 MiB**.
- Silero VAD filters out silent segments before transcription. You can compare results by running the same recording with the `--no-vad` flag.
- The JSON output includes `text`, `language`, `duration_seconds`, `speech_seconds` (after VAD processing), and `segments` (with timestamps). If no speech is detected, the `status` will be `no_speech`.

```bash
.venv/bin/python -m pytest -q
```

## Sample File Sources

- `samples/english.wav` is the JFK speech WAV sample from the whisper.cpp project. [Original whisper.cpp file](https://github.com/ggml-org/whisper.cpp/blob/master/samples/jfk.wav)
- `samples/mongolian.wav` is the file `10004504842788937788.wav` from the `mn_mn/test` subset of the Google FLEURS dataset. The original audio file has been renamed. [Google FLEURS, CC BY 4.0](https://huggingface.co/datasets/google/fleurs) · [License](https://creativecommons.org/licenses/by/4.0/)

## Real-world Recording Test

- For an 11-second English sample, Whisper Base correctly identified the spoken content and returned timestamped text. For a silent file, it returned `no_speech`. [English WAV sample](https://github.com/ggml-org/whisper.cpp/blob/master/samples/jfk.wav)
- Tested using 3 recordings from the FLEURS `mn_mn/test` set, with the language set to Mongolian (`mn`), VAD enabled, and CPU INT8 quantization. After converting text to lowercase and removing punctuation, a comparison against the reference text yielded **65 word errors out of 65 reference words (WER 100%)**. The Mongolian recognition performance of this 'Base' model proved insufficient for this specific dataset. In the next phase, we will compare this against a model fine-tuned for the Mongolian language. [Google FLEURS, CC BY 4.0](https://huggingface.co/datasets/google/fleurs)

[Upcoming Milestones](MILESTONES.md)

## Milestone 2 · Quality Assessment for Mongolian

We will compare the recognition results for the same recordings using Whisper Base and Small INT8 models, both with and without VAD (Voice Activity Detection). ```bash
.venv/bin/python -m app.cli evaluate evaluation/cases-mn.json --models base small
```

The output includes the Word Error Rate percentage (`wer_percent`)—both overall and by category—as well as the time taken for recognition and the Real-Time Factor (the ratio of processing time to audio duration). The WER calculation accounts for word substitutions, deletions, and insertions. The overall WER is derived by dividing the total number of word errors across all recordings by the total number of reference words. Case sensitivity and punctuation are normalized (ignored). The recognition time includes the duration for Voice Activity Detection (VAD) and text generation. Model loading, warm-up, and WAV file processing times are excluded from these measurements. The configuration—CPU, INT8 quantization, and the `mn` (Mongolian) language setting—remains constant across all test runs.

The evaluation dataset consists of three recordings from the FLEURS `mn_mn/test` set and one from the `mn_mn/dev` set, along with two modified versions: one with 10 dB of added white noise, and another containing a concatenation of Mongolian and English speech. The original FLEURS recordings have been categorized, with specific instances involving proper names or scientific terminology identified separately. Examples featuring background noise and mixed languages ​​have been curated from the source recordings. You can verify the results for this small test set—consisting of six recordings—using your own audio files. [Evaluation manifest](evaluation/cases-mn.json) · [FLEURS dataset and license](https://huggingface.co/datasets/google/fleurs) · [FLEURS speaker distribution](https://simran-khanuja.github.io/assets/fleurs_slt.pdf) · [English source recording](https://github.com/ggml-org/whisper.cpp/blob/master/samples/jfk.wav)

The CTranslate2 INT8 version of the 'Small' model is available in the `.models/small` directory. If you have your own CTranslate2 model, you can provide the path to the model directory instead of the model name. To use a different model for transcription, specify `--model small` (or the relevant model name), and use `--no-vad` to disable VAD (Voice Activity Detection). [Source for the Small INT8 model](https://huggingface.co/trenchstravy/faster-whisper-small-int8)

### Benchmarks for this device

The total duration of the six recordings is 70.42 seconds. Each row represents the aggregate results for all recordings under the specified configuration.

| Model | VAD | Total WER | Total Transcription Time |
|---|---|---:|---:|
| Base | Enabled | 100.00% | 35.70 sec |
| Base | Off| Enabled | 108.26% | 40.51 sec |
| Small | Enabled | 114.88% | 175.19 sec |
| Small | Disabled | 114.88% | 217.93 sec |

WER can exceed 100%. Adding words not present in the reference is also counted as an error. [Saved results for each recording](evaluation/results-mn.json)


## Milestone 3 · Recording from a Microphone

```bash
.venv/bin/python -m app.microphone
```

Opens the [microphone interface](http://127.0.0.1:8004). Select your language and click **Record**; grant permission if the browser asks to use the microphone. The status will change once speech begins. Silero VAD will automatically end the recording after a pause of approximately one second following the speech. You can also stop it manually using the **Finish** button. If no speech is detected within the first eight seconds, the interface will notify you of the status. Each recording can last up to 30 seconds.

The **Cancel** button releases the microphone and discards the results of that attempt. Specific status indicators appear when a microphone cannot be found, permission to use it has not been granted, no speech is detected, or the model fails to function. Audio from the browser is transmitted to the local server on this computer in 16 kHz mono PCM format. Recordings are not saved as files. [Regarding microphone permissions](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia)

You can select the recognition model using the `--model` flag and the local port using the `--port` flag. The default model is "Base." The current quality of Mongolian language recognition is shown in the table for Milestone 2.

## Milestone 4 · Drafting via Voice in AIChatAssistant

Launch the microphone server for this project on port `8004`. Set `SPEECH_BASE_URL=http://127.0.0.1:8004` in the AIChatAssistant `.env` file and restart the chat application. Text generated via the **Record with Microphone** button will be added as a draft in the input field. Before sending, the user can edit words, names, or dates. [Chat Instructions](../AIChatAssistant/README.md#project-09--чатад-дуугаар-ноорог-бичих)