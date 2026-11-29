# OCR adapter for the member-space ingestion pipeline (order 1910)

A small, dependency-light OCR layer that turns scanned member-space documents
into `ocr_text` blocks. It exposes one protocol, two adapters, an offline
local recogniser and a paragraph merge that keeps page numbers.

* Adapter protocol: `recognize(image_bytes) -> list[OcrLine]` where an
  `OcrLine` carries `text`, `bbox` and `confidence`.
* Local adapter: PP-OCR models through ONNXRuntime, CPU only, weights inside
  the wheel, no outbound call of any kind.
* PDF pages flagged `needs_ocr` are rasterised at 200 dpi before recognition;
  `png`/`jpg` bytes go straight to the engine.
* Lines are merged into paragraphs by coordinates, then emitted as
  `ocr_text` blocks that carry `page_no` and a per-line `low_confidence` flag.

## Install

```
pip install -r requirements.txt        # pytest, Pillow, numpy, PyMuPDF
pip install -r requirements-ocr.txt    # + rapidocr-onnxruntime, onnxruntime
```

`requirements.txt` alone installs the interface and every test that does not
need a recogniser. `requirements-ocr.txt` adds the default engine.
`requirements-paddle.txt` adds the PaddleOCR engine named in the order.

## Run

```
python scripts/make_samples.py samples     # render the three fictional pages
python scripts/check_env.py               # what this machine can actually run
python scripts/cer_eval.py                # per-sample CER against the ground truth
python scripts/cer_eval.py --json docs/checks/cer-onnx.json
python -m pytest -q                       # full suite
$env:KB_OCR_OFFLINE_SCAN='1'; python -m pytest -q   # suite with sockets blocked
```

`make_samples.py` is deterministic: the PNG bytes and the CER numbers do not
change between runs, so `docs/checks/cer-onnx.log` stays reproducible.

## Configuration

| variable | default | meaning |
| --- | --- | --- |
| `KB_OCR_PROVIDER` | `local` | which adapter `get_adapter()` builds: `local` or `cloud` |
| `KB_OCR_MIN_CONF` | `0.6` | a line below this confidence is flagged for review |
| `KB_OCR_DPI` | `200` | rasterisation density for `needs_ocr` PDF pages |
| `KB_OCR_BACKEND` | `auto` | engine behind the local adapter: `auto`, `onnx`, `paddle` |
| `KB_OCR_MODEL_DIR` | unset | directory holding PaddleOCR weights; required by `paddle` |
| `KB_OCR_DESKEW` | `true` | estimate and remove page rotation before recognition |
| `KB_OCR_DENOISE` | `1` | median filter size; `1` disables it |
| `KB_OCR_CLOUD_ENDPOINT` | unset | endpoint used by the cloud adapter |

An unknown value fails at start-up with the list of accepted values instead of
silently falling back to another provider: a typo in `KB_OCR_PROVIDER` must
not send documents to a different engine.

## Using the adapter

```python
from kbocr.adapters.ocr.factory import get_adapter
from kbocr.pipelines.ocr_ingest import ingest_image, ingest_pdf

adapter = get_adapter()                  # reads KB_OCR_PROVIDER from the env
blocks = ingest_image(png_bytes, adapter)
blocks = ingest_pdf(pdf_bytes, adapter)  # only pages that need OCR

block = blocks[0].to_dict()
block["type"]       # 'ocr_text'
block["page_no"]    # 1-based page the block came from
block["meta"]["low_confidence"]           # any line under the threshold
block["meta"]["low_confidence_line_count"]
block["meta"]["lines"]                   # text, bbox, confidence per line
```

## Recognising directly

```python
from kbocr.adapters.ocr.base import OcrAdapter

for line in adapter.recognize(image_bytes):
    print(line.text, line.bbox, line.confidence)
```

`OcrAdapter` is a `runtime_checkable` protocol, so a fake adapter in a test
satisfies it with nothing more than the two attributes it needs.

## Paragraph merge

`merge_paragraphs()` joins two consecutive lines when the vertical gap is at
most `0.75 x` the previous line height **and** the left edge moved by at most
`20 px`. A blank line is skipped but does not break the paragraph; a wider gap
or a bigger horizontal jump starts a new one. Both numbers are keyword
arguments (`line_gap_ratio`, `x_drift`) so a different layout can tune them
without a code change.

## Engines

| backend | requirement | notes |
| --- | --- | --- |
| `onnx` (default) | `rapidocr-onnxruntime` | PP-OCR detection + recognition as ONNX; weights ship in the wheel |
| `paddle` | `paddleocr` + `KB_OCR_MODEL_DIR` | the engine named in the order; weights are mounted, not downloaded |

`auto` picks the first installed engine and raises `OcrBackendUnavailable` when
none is present. There is deliberately no silent fallback: an ingestion job
that cannot recognise a page must say so.

PaddleOCR is the reference engine. Export its detection, classification and
recognition models to `KB_OCR_MODEL_DIR`; the backend loads them from disk and
never reaches the network. When the directory is missing the error names the
exact path so an operator can mount it.

## Evidence

| file | what it proves |
| --- | --- |
| `docs/checks/cer-onnx.log` | per-sample CER of the real engine against the ground truth |
| `docs/checks/cer-onnx.json` | the same numbers as data |
| `docs/checks/pytest.log` | the full suite, green |
| `docs/checks/pytest-offline.log` | the full suite again with every socket blocked |
| `docs/checks/env.json` | interpreter, library versions, available backends |

## Samples

`samples/` holds three invented pages - a service manual with a ruled table, a
policy page, and a duty log photographed at a slight angle - each with a
`*.gt.txt` transcript and a `*.meta.txt` description. The text is fictional;
the pages exist only to make the CER number checkable.
