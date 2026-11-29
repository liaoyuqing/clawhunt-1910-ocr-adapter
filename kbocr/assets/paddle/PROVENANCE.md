# Provenance of the bundled PP-OCR weights

These files are the inference models published with PaddleOCR 2.7.3 for
English documents. They are committed here so that a fresh clone recognises
pages with the network switched off (AC4) instead of reaching for a download
on first run.

| engine | upstream model |
| --- | --- |
| detection | `en_PP-OCRv3_det_infer` |
| recognition | `en_PP-OCRv4_rec_infer` |
| classification | `ch_ppocr_mobile_v2.0_cls_infer` |

Nothing here was retrained, fine-tuned or edited. To use your own or an
audited set instead, point `KB_OCR_MODEL_DIR` at a directory laid out as
`det/`, `rec/`, `cls/`; the code path and the tests stay the same.

## Checksums

`tests/test_offline.py` recomputes every SHA-256 below and fails when a
weight file has been replaced without updating this table.

```
cls/inference.pdiparams d1efda1b80e174b4fcb168a035ac96c1af4938892bd86a55f300a6027105d08c
cls/inference.pdiparams.info ee0c2eaa4c09814802bf520c01dfdbc1345dc2879dc9e67424d32c7b0ee88e59
cls/inference.pdmodel 3c4337ec61722a20b1dca2e5bfaffc313c0592bc89ad6e0d45168224186f6683
det/inference.pdiparams 83676ec730627ab4502f401410a4b6a3ce1c0bb98fa249b71db055b6bddae051
det/inference.pdiparams.info 2fe414d9eadf914bf44e3f9ba212988a6f26f364e4f87c6d0af57438ffffc0c4
det/inference.pdmodel c4bfb1b05d9d1d5a760801eaf6d20180ef7e47bcc675fb17d1f3a89da5fef427
rec/inference.pdiparams 75f64a1ffb70c56b7a25655963ca16f5bf3286202e3f52ac972bee05cdee2f56
rec/inference.pdiparams.info 710d9f3d7c503067ae708f4bc3adc6973c0d6391adb7a1470c36eb70da6b5b83
rec/inference.pdmodel 85b952f05f709af259cfe4254012aa7208bef0998f71f57a15495446f25ccd43
```
