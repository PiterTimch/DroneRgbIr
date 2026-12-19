# Multi-class RGB + IR web client

The FastAPI app serves the upload client at `/`. It lists the checkpoint files under `WEIGHTS_DIR`; select one of the `supervised_late_seed*.pt` checkpoints created by `experiment2/facade_multiclass_supervised_late.py`.

Add one row for every capture pair and select exactly one RGB image and one corresponding IR image per row. Pairing is positional: the first RGB upload matches the first IR upload, and so on. The client sends one request to `POST /report/batch` and downloads both `thermal_audit.md` and `thermal_audit.pdf` from that response. Batch reports support up to 50 pairs.

The report preserves model class identifiers and presents class descriptions as working interpretations. Its discussion of heat transfer is qualitative. The training input is normalized per frame and is not a calibrated thermogram, so the service cannot calculate surface temperature or heat loss in watts from these files.

The multi-class FULL training workflow keeps the two U-Net branches unchanged. After selecting the best branch checkpoints, it fits a low-dimensional convex multinomial logit calibrator on validation logits only: shared non-negative RGB/IR slopes plus class-specific intercepts. It then applies the configured Gaussian smoothing and selects image-presence thresholds on validation before the final test evaluation. The fitted calibration parameters are stored in the `.pt` checkpoint and used by the server at inference time. This generalizes the binary calibration proposal to six softmax classes; it is not the binary three-parameter formula verbatim.

Run locally after installing the project:

```powershell
$env:WEIGHTS_DIR = "weights"
uvicorn thermal_audit.api.app:app --app-dir src --reload
```

Then open `http://127.0.0.1:8000/`. The API remains available under `/docs`.
