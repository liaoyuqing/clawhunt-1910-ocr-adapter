# OCR adapter for the member-space ingestion pipeline (order 1910)

One protocol, two adapters, a local recogniser that runs with the network
switched off, and a coordinate merge that turns recognised lines into
`ocr_text` blocks that still know which page they came from.

* Protocol: `recognize(image_bytes) -> list[OcrLine]`, each line carrying
  `text`, `bbox` and `confidence`.
* `LocalOcrAdapter` runs PaddleOCR (PP-OCR det + cls + rec) on CPU. The weights
  are committed under `kbocr/assets/paddle/{det,rec,cls}`, so a fresh clone
  recognises pages without downloading anything.
* PDF pages the text layer cannot cover are rasterised at `KB_OCR_DPI`
  (default 200) and then recognised; `png`/`jpg` bytes go straight in.
* Lines are merged into paragraphs by coordinates and emitted as `ocr_text`
  blocks carrying `page_no`; any line under `KB_OCR_MIN_CONF` (default 0.6)
  sets `meta.low_confidence`.
* `KB_OCR_PROVIDER=local|cloud` picks the adapter; an unknown value raises
  instead of silently sending documents to another engine.

## Acceptance criteria and where each one is proven

| AC | requirement | implementation | test |
| --- | --- | --- | --- |
| AC1 | sample CER <= 10%, eval script output attached | `scripts/cer_eval.py`, `kbocr/metrics.py` | `tests/test_cer.py`; log `docs/checks/cer-paddle.log` |
| AC2 | low-confidence lines marked | `kbocr/adapters/ocr/base.py`, `kbocr/pipelines/ocr_ingest.py` | `tests/test_low_conf.py` |
| AC3 | provider switch selects the matching adapter | `kbocr/adapters/ocr/factory.py`, `kbocr/config.py` | `tests/test_factory.py` |
| AC4 | recognition still passes with the network off | `kbocr/adapters/ocr/backends.py`, bundled weights | `tests/test_offline.py`; log `docs/checks/pytest-offline.log` |

## Install

```
pip install -r requirements.txt          # pytest, Pillow, numpy, PyMuPDF
pip install -r requirements-paddle.txt   # + paddlepaddle, paddleocr (default engine)
pip install -r requirements-ocr.txt      # fallback: ONNXRuntime edition, no numpy pin
```

`requirements.txt` alone installs the interface and every test that does not
need a recogniser. The Paddle runtime needs numpy 1.x; that pin lives in
`requirements-paddle.txt` because it is a property of the Paddle wheels, not
of this package.

## Run

```
python scripts/check_env.py                    # interpreter, engines, settings
python scripts/cer_eval.py                     # per-sample CER against the transcripts
python scripts/cer_eval.py --json docs/checks/cer-paddle.json
python scripts/make_samples.py samples         # regenerate the committed pages
python -m pytest -q                            # full suite
```

With the network off (AC4), the whole suite runs behind a socket guard:

```
$env:KB_OCR_OFFLINE_SCAN='1'; python -m pytest -q
```

Any `connect`, `connect_ex`, `create_connection` or `getaddrinfo` during that
run is recorded and fails the session, so the green result is evidence and not
a coincidence of the machine being online.

## Configuration

| variable | default | meaning |
| --- | --- | --- |
| `KB_OCR_PROVIDER` | `local` | adapter built by `get_adapter()`: `local` or `cloud` |
| `KB_OCR_MIN_CONF` | `0.6` | a line strictly below this confidence is flagged |
| `KB_OCR_DPI` | `200` | rasterisation density for PDF pages that need OCR |
| `KB_OCR_BACKEND` | `auto` | engine behind the local adapter: `auto`, `paddle`, `onnx` |
| `KB_OCR_MODEL_DIR` | unset | overrides the committed PaddleOCR weights |
| `KB_OCR_DESKEW` | `true` | estimate and remove page rotation before recognition |
| `KB_OCR_DENOISE` | `1` | median filter size; `1` disables it |
| `KB_OCR_MIN_CHARS_PER_PAGE` | `64` | a PDF page with fewer text-layer characters is a scan |
| `KB_OCR_CLOUD_ENDPOINT` | unset | endpoint used by the cloud adapter |

## Using the adapter

```python
from kbocr.adapters.ocr.factory import get_adapter
from kbocr.pipelines.ocr_ingest import ingest_image, ingest_pdf

adapter = get_adapter()                  # reads KB_OCR_PROVIDER from the env
blocks = ingest_image(png_bytes, adapter)
blocks = ingest_pdf(pdf_bytes, adapter)  # only pages that need OCR

block = blocks[0].to_dict()
block["type"]                            # 'ocr_text'
block["page_no"]                         # 1-based page the block came from
block["meta"]["low_confidence"]          # any line under the threshold
block["meta"]["low_confidence_line_count"]
block["meta"]["lines"]                   # text, bbox, confidence per line
```

`needs_ocr_pages()` accepts `min_chars_per_page` (and the variable above) so a
document whose template pages carry a short header is not mistaken for a scan.

## Paragraph merge

`merge_paragraphs()` joins two consecutive lines when the vertical gap is at
most `0.75 x` the previous line height **and** the left edge moved by at most
`20 px`. A blank line is skipped but does not break the paragraph; a wider gap
or a bigger horizontal jump starts a new one. Both numbers are keyword
arguments (`line_gap_ratio`, `x_drift`).

## Engines

| backend | requirement | notes |
| --- | --- | --- |
| `paddle` (default) | `paddleocr` + `paddlepaddle` | PP-OCR; weights committed in the repo, mounted through `KB_OCR_MODEL_DIR` when overridden |
| `onnx` | `rapidocr-onnxruntime` | same PP-OCR models as ONNX; keeps the package usable where the Paddle runtime cannot be installed |

`auto` tries `paddle` then `onnx` and raises `OcrBackendUnavailable` when
neither is importable. There is no silent fallback to a cloud service: an
ingestion job that cannot recognise a page must say so.

`kbocr/assets/paddle/PROVENANCE.md` records the upstream model names and a
SHA-256 for every weight file; `tests/test_offline.py` recomputes them, so a
swapped binary fails the suite instead of passing quietly. Set
`KB_OCR_MODEL_DIR` to use your own audited weights instead.

PaddleOCR cannot open model files under a non-ASCII path. When the repository
is checked out below a path containing such characters, the backend copies the
weights once to a temporary ASCII directory and loads them from there; the
original files are never modified.

## Evidence

| file | what it proves |
| --- | --- |
| `docs/checks/cer-paddle.log` | per-sample CER of the real engine against the transcripts |
| `docs/checks/cer-paddle.json` | the same numbers as data |
| `docs/checks/pytest.log` | the full suite, green |
| `docs/checks/pytest-offline.log` | the full suite again with every socket blocked |
| `docs/checks/env.json` | interpreter, library versions, available backends |
| `kbocr/assets/paddle/PROVENANCE.md` | what the committed weights are and their SHA-256 digests |

## Samples

`samples/` holds five invented pages, each with a `*.gt.txt` transcript and a
`*.meta.txt` description: a service manual with a ruled table, a policy page,
the same manual photographed at an angle, a harder copy of the policy page,
and a low-contrast small-type copy of the manual. The text is fictional. Each
page is passed through blur, downscale and a JPEG round trip so it is a scan
rather than a clean render; `tests/test_cer.py` checks that property and that
the committed PNGs match a fresh render byte for byte.

The CER evaluation reads the committed `sample*.png` files, so it runs on a
fresh clone without regenerating anything:

```
$ python scripts/cer_eval.py
adapter=local backend=paddle samples=5 threshold=0.10
sample1 cer=0.0000 cer_raw=0.0000 ref=812 edits=0 ...
```