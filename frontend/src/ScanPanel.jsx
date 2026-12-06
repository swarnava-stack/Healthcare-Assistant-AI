import { useState } from "react";
import { api } from "./api";

/**
 * Scan panel.
 *
 * The rule this component enforces: when the backend says "abstain", no
 * percentage is rendered. Not greyed out, not zero -- absent. A number the
 * model cannot back up is worse than no number.
 */
export default function ScanPanel({ onResult }) {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  function pick(e) {
    const f = e.target.files?.[0] || null;
    setFile(f);
    setResult(null);
    setError("");
    if (preview) URL.revokeObjectURL(preview);
    // DICOM can't be previewed by a browser, so only preview real images.
    const isImage = f && /\.(png|jpe?g|tiff?|bmp)$/i.test(f.name);
    setPreview(isImage ? URL.createObjectURL(f) : null);
  }

  async function analyse(e) {
    e.preventDefault();
    if (!file) return;
    setBusy(true);
    setError("");
    setResult(null);
    const fd = new FormData();
    fd.append("file", file);
    try {
      const r = await api("/scan", { method: "POST", body: fd });
      setResult(r);
      onResult?.(r);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  const reported = result?.decision === "report";

  return (
    <section className="card">
      <h2>Scan check</h2>
      <p className="muted">
        Upload a chest X-ray or CT slice. The model estimates risk. It does not
        diagnose and does not stage.
      </p>

      <form onSubmit={analyse} className="stack">
        <label className="dropzone">
          <input type="file" accept=".dcm,.dicom,.png,.jpg,.jpeg,.tif,.tiff,.bmp"
                 onChange={pick} hidden />
          <span>{file ? file.name : "Choose an image or DICOM file"}</span>
          <span className="muted small">or click to browse</span>
        </label>

        {preview && <img src={preview} alt="preview" className="preview" />}

        <button disabled={!file || busy}>
          {busy ? "Analysing…" : "Analyse scan"}
        </button>
      </form>

      {error && <p className="error">{error}</p>}

      {result && (
        <div className={reported ? "result report" : "result abstain"}>
          <div className="verdict">{result.label}</div>

          {reported ? (
            <div className="big">{result.risk_percent.toFixed(1)}%</div>
          ) : (
            <div className="big muted">— no score —</div>
          )}

          <p>{result.message}</p>

          <p className="muted small">
            {result.modality_detected && <>Detected: {result.modality_detected.toUpperCase()} · </>}
            Confidence {result.confidence_percent}%
            {reported ? "" : " (below the reporting threshold)"}
          </p>

          {result.model_info?.is_demo && (
            <p className="demo-note">
              Demo model: trained on synthetic images, not patient data. Replace it
              with your own for real results.
            </p>
          )}

          <p className="disclaimer">
            Research prototype. Not a medical device. Staging is not assessed.
          </p>
        </div>
      )}
    </section>
  );
}
