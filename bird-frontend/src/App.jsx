import { useState, useRef, useCallback } from "react";
import "./App.css";

const API_URL = "/identify";

function formatResult(text) {
  const parts = text.split(/(\*\*.*?\*\*)/g);
  return parts.map((part, i) => {
    if (part.startsWith("**") && part.endsWith("**")) {
      return <strong key={i}>{part.slice(2, -2)}</strong>;
    }
    const urlRegex = /(https:\/\/en\.wikipedia\.org\/wiki\/[^\s)]+)/g;
    const subParts = part.split(urlRegex);
    return subParts.map((sub, j) => {
      if (urlRegex.test(sub)) {
        urlRegex.lastIndex = 0;
        return (
          <a key={`${i}-${j}`} href={sub} target="_blank" rel="noopener noreferrer" className="wiki-inline-link">
            📖 Wikipedia
          </a>
        );
      }
      urlRegex.lastIndex = 0;
      return sub;
    });
  });
}

function FeatherIcon() {
  return (
    <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
      <path d="M20.24 12.24a6 6 0 0 0-8.49-8.49L5 10.5V19h8.5z" />
      <line x1="16" y1="8" x2="2" y2="22" />
      <line x1="17.5" y1="15" x2="9" y2="15" />
    </svg>
  );
}

function SpinnerIcon() {
  return (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
      <path className="spinner-path" d="M21 12a9 9 0 11-6.219-8.56" />
    </svg>
  );
}

function ScoreBar({ score }) {
  const pct = Math.round(score * 100);
  const colorClass = score > 0.8 ? "score-high" : score > 0.6 ? "score-mid" : "score-low";
  return (
    <div className="score-bar-wrapper">
      <div className="score-bar-track">
        <div className={`score-bar-fill ${colorClass}`} style={{ width: `${pct}%` }} />
      </div>
      <span className={`score-label ${colorClass}`}>{pct}%</span>
    </div>
  );
}

function CandidateCard({ candidate, index }) {
  return (
    <div className="candidate-card">
      <div className="candidate-header">
        <div>
          <div className="candidate-name-row">
            <span className="candidate-rank">#{index + 1}</span>
            <span className="candidate-name">{candidate.name}</span>
          </div>
          <div className="candidate-scientific">{candidate.scientific}</div>
        </div>
      </div>
      <ScoreBar score={candidate.score} />
      <p className="candidate-desc">
        {candidate.description.substring(0, 110)}…
      </p>
      {candidate.wikipedia_url && (
        <a href={candidate.wikipedia_url} target="_blank" rel="noopener noreferrer" className="candidate-wiki-link">
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M18 13v6a2 2 0 01-2 2H5a2 2 0 01-2-2V8a2 2 0 012-2h6" />
            <polyline points="15 3 21 3 21 9" />
            <line x1="10" y1="14" x2="21" y2="3" />
          </svg>
          Wikipedia
        </a>
      )}
    </div>
  );
}

export default function BirdIdentifier() {
  const [description, setDescription] = useState("");
  const [image, setImage] = useState(null);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [dragOver, setDragOver] = useState(false);
  const fileRef = useRef(null);
  const resultsRef = useRef(null);

  const handleFile = useCallback((file) => {
    if (!file || !file.type.startsWith("image/")) return;
    setImage(file);
    setPreview(URL.createObjectURL(file));
  }, []);

  const clearImage = () => {
    setImage(null);
    setPreview(null);
    if (fileRef.current) fileRef.current.value = "";
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  };

  const identify = async () => {
    if (!description.trim() && !image) return;
    setLoading(true);
    setResult(null);
    setError(null);

    const formData = new FormData();
    if (description.trim()) formData.append("description", description.trim());
    // if (image) formData.append("image", image);
    if (image) formData.append("images", image);

    try {
      const res = await fetch(API_URL, { method: "POST", body: formData });
      const data = await res.json();
      if (data.error) {
        setError(data.error);
      } else {
        setResult(data);
        setTimeout(() => resultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }), 100);
      }
    } catch {
      setError("Could not reach the server. Make sure Flask is running.");
    } finally {
      setLoading(false);
    }
  };

  const canSubmit = (description.trim() || image) && !loading;

  return (
    <div className="app">
      <header className="app-header">
        <div className="app-title-row">
          <div className="app-icon"><FeatherIcon /></div>
          <h1 className="app-title">Bird Identifier</h1>
        </div>
        <p className="app-subtitle">
          Describe a bird, upload a photo, or both — and let AI identify it for you
        </p>
        <div className="app-divider" />
      </header>

      <div className="app-body">

        {/* Text description */}
        <section className="card">
          <label className="field-label">Description</label>
          <textarea
            className="description-input"
            value={description}
            onChange={e => setDescription(e.target.value)}
            placeholder="e.g. small brown spotted bird with a pale eyebrow stripe, found near South American grasslands…"
            rows={4}
            onFocus={e => e.target.classList.add("focused")}
            onBlur={e => e.target.classList.remove("focused")}
          />
          <div className="field-hint">Include size, color, markings, habitat, or behavior</div>
        </section>

        {/* Image upload */}
        <section className="card">
          <label className="field-label">Photo</label>

          {preview ? (
            <div className="preview-row">
              <img src={preview} alt="Preview" className="preview-img" />
              <div className="preview-meta">
                <div className="preview-filename">{image?.name}</div>
                <div className="preview-size">{image ? `${(image.size / 1024).toFixed(0)} KB` : ""}</div>
                <button onClick={clearImage} className="remove-btn">Remove</button>
              </div>
            </div>
          ) : (
            <div
              className={`upload-area ${dragOver ? "drag-over" : ""}`}
              onDragOver={e => { e.preventDefault(); setDragOver(true); }}
              onDragLeave={() => setDragOver(false)}
              onDrop={handleDrop}
              onClick={() => fileRef.current?.click()}
            >
              <div className="upload-icon">🖼</div>
              <p className="upload-text">Click to upload or drag a photo here</p>
              <p className="upload-hint">JPG, PNG, WEBP</p>
            </div>
          )}
          <input
            ref={fileRef}
            type="file"
            accept="image/jpeg,image/png,image/webp"
            className="file-input"
            onChange={e => handleFile(e.target.files[0])}
          />
        </section>

        {/* Submit */}
        <button
          onClick={identify}
          disabled={!canSubmit}
          className={`submit-btn ${canSubmit ? "submit-btn--active" : "submit-btn--disabled"}`}
        >
          {loading ? (
            <>
              <div className="spinner"><SpinnerIcon /></div>
              Identifying…
            </>
          ) : (
            <>
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
                <circle cx="11" cy="11" r="8" />
                <line x1="21" y1="21" x2="16.65" y2="16.65" />
              </svg>
              Identify Bird
            </>
          )}
        </button>

        {/* Error */}
        {error && (
          <div className="error-msg fade-up">{error}</div>
        )}

        {/* Results */}
        {result && (
          <div ref={resultsRef} className="results fade-up">

            {result.top_match_url && (
              <a href={result.top_match_url} target="_blank" rel="noopener noreferrer" className="top-match-link">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <path d="M18 13v6a2 2 0 01-2 2H5a2 2 0 01-2-2V8a2 2 0 012-2h6" />
                  <polyline points="15 3 21 3 21 9" />
                  <line x1="10" y1="14" x2="21" y2="3" />
                </svg>
                View most likely match on Wikipedia
              </a>
            )}

            <section className="card">
              <div className="field-label">AI Analysis</div>
              <div className="result-text">
                {formatResult(result.result)}
              </div>
            </section>

            <section className="card">
              <div className="field-label">Top Candidates from Database</div>
              <div className="candidates-grid">
                {result.candidates.map((c, i) => (
                  <CandidateCard key={i} candidate={c} index={i} />
                ))}
              </div>
            </section>

          </div>
        )}
      </div>
    </div>
  );
}