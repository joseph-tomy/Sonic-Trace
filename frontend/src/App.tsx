import React, { useEffect, useMemo, useRef, useState } from "react";
import Plotly from "plotly.js-dist-min";
import { PlotlyChart } from "./components/PlotlyChart";
import { explainRegion, explainVerdict } from "./explanations";
import type { AnalysisResponse, BenchmarkResponse, HistoryEntry } from "./types";

const HISTORY_STORAGE_KEY = "sonar_recent_checks_v1";
const MAX_HISTORY_ITEMS = 5;

function loadStoredHistory(): HistoryEntry[] {
  try {
    const raw = localStorage.getItem(HISTORY_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.slice(0, MAX_HISTORY_ITEMS).map((item) => ({ ...item, audioUrl: null }));
  } catch {
    return [];
  }
}

function saveStoredHistory(entries: HistoryEntry[]): void {
  try {
    const serializable = entries.slice(0, MAX_HISTORY_ITEMS).map(({ id, checkedAt, report }) => ({
      id,
      checkedAt,
      report,
    }));
    localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(serializable));
  } catch {
    // Ignore storage quota errors cleanly
  }
}

const DETECTOR_COLORS: Record<string, string> = {
  lpc_residual: "#fde047",
  energy_silence: "#fb923c",
  spectral_flux: "#c084fc",
  mfcc_divergence: "#f472b6",
  isolation_forest: "#2dd4bf",
  pitch_continuity: "#84cc16",
  copy_move: "#f87171",
};

function verdictClass(verdict: string): string {
  const v = verdict.toLowerCase();
  if (v.includes("high")) return "verdict-badge verdict-high";
  if (v.includes("moderate")) return "verdict-badge verdict-moderate";
  if (v.includes("low")) return "verdict-badge verdict-low";
  return "verdict-badge verdict-clean";
}

export const App: React.FC = () => {
  const [report, setReport] = useState<AnalysisResponse | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [history, setHistory] = useState<HistoryEntry[]>(() => loadStoredHistory());
  const [activeHistoryId, setActiveHistoryId] = useState<string | null>(null);
  const [benchmark, setBenchmark] = useState<BenchmarkResponse | null>(null);
  const [showBenchmark, setShowBenchmark] = useState(false);
  const [showSpectrogram, setShowSpectrogram] = useState(true);
  const [enabledDetectors, setEnabledDetectors] = useState<Record<string, boolean>>({
    lpc_residual: true,
    energy_silence: true,
    spectral_flux: true,
    mfcc_divergence: true,
    isolation_forest: true,
    pitch_continuity: true,
    copy_move: true,
  });
  const [loading, setLoading] = useState(false);
  const [sensitivity, setSensitivity] = useState<"strict" | "balanced" | "high">("balanced");
  const [error, setError] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [activeRegionId, setActiveRegionId] = useState<number | null>(null);
  const [expandedTechIds, setExpandedTechIds] = useState<Record<number, boolean>>({});

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const sessionUrlsRef = useRef<string[]>([]);
  const lastFileRef = useRef<File | null>(null);

  useEffect(() => {
    fetch("/api/benchmark")
      .then((r) => (r.ok ? r.json() : { available: false }))
      .then((d) => setBenchmark(d))
      .catch(() => {});

    return () => {
      sessionUrlsRef.current.forEach((url) => URL.revokeObjectURL(url));
    };
  }, []);

  const seekAudioTo = (timeSec: number) => {
    const el = audioRef.current;
    if (!el) return;
    el.currentTime = Math.max(0, timeSec);
    el.play().catch(() => {});
  };

  const selectHistoryEntry = (entry: HistoryEntry) => {
    setError(null);
    setActiveRegionId(null);
    setExpandedTechIds({});
    setActiveHistoryId(entry.id);
    setReport(entry.report);
    setAudioUrl(entry.audioUrl ?? null);
    lastFileRef.current = entry.file ?? null;
  };

  const clearHistory = () => {
    sessionUrlsRef.current.forEach((url) => URL.revokeObjectURL(url));
    sessionUrlsRef.current = [];
    lastFileRef.current = null;
    setHistory([]);
    setActiveHistoryId(null);
    try {
      localStorage.removeItem(HISTORY_STORAGE_KEY);
    } catch {
      // Ignore storage errors
    }
  };

  const analyzeFile = async (
    file: File,
    mode: "strict" | "balanced" | "high" = sensitivity,
    reuseAudioUrl?: string | null
  ) => {
    setLoading(true);
    setError(null);
    setActiveRegionId(null);

    try {
      const form = new FormData();
      form.append("file", file);
      const resp = await fetch(`/api/analyze?sensitivity=${encodeURIComponent(mode)}`, {
        method: "POST",
        body: form,
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || `Request failed (${resp.status})`);
      }

      const localUrl = reuseAudioUrl || URL.createObjectURL(file);
      if (!reuseAudioUrl) {
        sessionUrlsRef.current.push(localUrl);
      }
      lastFileRef.current = file;
      setAudioUrl(localUrl);

      const typedReport = data as AnalysisResponse;
      const newEntry: HistoryEntry = {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        checkedAt: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }),
        report: typedReport,
        audioUrl: localUrl,
        file,
      };
      setReport(typedReport);
      setExpandedTechIds({});
      setActiveHistoryId(newEntry.id);
      setHistory((prev) => {
        const next = [newEntry, ...prev].slice(0, MAX_HISTORY_ITEMS);
        saveStoredHistory(next);
        return next;
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to analyze audio");
    } finally {
      setLoading(false);
    }
  };

  const plotData = useMemo<Plotly.Data[]>(() => {
    if (!report) return [];
    const { timeline, spectrogram } = report;
    const traces: Plotly.Data[] = [];

    // Row 1: Waveform envelope (yaxis: y)
    traces.push({
      x: timeline.times_sec,
      y: timeline.waveform_envelope,
      type: "scatter",
      mode: "lines",
      name: "Waveform Envelope",
      line: { color: "#fbbf24", width: 1.8 },
      fill: "tozeroy",
      fillcolor: "rgba(251, 191, 36, 0.24)",
      xaxis: "x",
      yaxis: "y",
    });

    // Optional Row 2: Compact Spectrogram (yaxis: y2)
    if (showSpectrogram && spectrogram.z_db.length > 0) {
      traces.push({
        x: spectrogram.times_sec,
        y: spectrogram.freqs_hz,
        z: spectrogram.z_db,
        type: "heatmap",
        colorscale: [
          [0, "#111218"],
          [0.22, "#2d225a"],
          [0.48, "#7e226e"],
          [0.74, "#ea580c"],
          [0.92, "#facc15"],
          [1, "#fef9c3"],
        ],
        showscale: false,
        name: "Spectrogram (dB)",
        xaxis: "x",
        yaxis: "y2",
      });
    }

    const fusedAxis = showSpectrogram ? "y3" : "y2";
    const detAxis = showSpectrogram ? "y4" : "y3";

    traces.push(
      {
        x: timeline.times_sec,
        y: timeline.fused_boundary_score,
        type: "scatter",
        mode: "lines",
        name: "Fused Boundary",
        line: { color: "#ff7b29", width: 2.6 },
        xaxis: "x",
        yaxis: fusedAxis,
      },
      {
        x: timeline.times_sec,
        y: timeline.fused_region_score,
        type: "scatter",
        mode: "lines",
        name: "Fused Region",
        line: { color: "#ff4d79", width: 2.4, dash: "dot" },
        xaxis: "x",
        yaxis: fusedAxis,
      }
    );

    Object.entries(timeline.detector_scores).forEach(([detName, arr]) => {
      if (!enabledDetectors[detName]) return;
      traces.push({
        x: timeline.times_sec,
        y: arr,
        type: "scatter",
        mode: "lines",
        name: detName,
        line: { color: DETECTOR_COLORS[detName] ?? "#e2e4f0", width: 1.8 },
        xaxis: "x",
        yaxis: detAxis,
      });
    });

    return traces;
  }, [report, showSpectrogram, enabledDetectors]);

  const plotLayout = useMemo<Partial<Plotly.Layout>>(() => {
    if (!report) return {};
    const shapes: Partial<Plotly.Shape>[] = report.suspicious_regions.map((r) => {
      const isPoint = Math.abs(r.t_end - r.t_start) < 0.02;
      const x0 = isPoint ? Math.max(0, r.peak_time - 0.03) : r.t_start;
      const x1 = isPoint ? r.peak_time + 0.03 : r.t_end;
      const isSelected = r.region_id === activeRegionId;
      return {
        type: "rect",
        xref: "x",
        yref: "paper",
        x0,
        x1,
        y0: 0,
        y1: 1,
        fillcolor: isSelected ? "rgba(250, 204, 21, 0.28)" : "rgba(251, 146, 60, 0.20)",
        line: { color: isSelected ? "#fde047" : "#fb923c", width: isSelected ? 2.5 : 1.8 },
      };
    });

    const axisChrome = {
      gridcolor: "rgba(255, 255, 255, 0.11)",
      zerolinecolor: "rgba(255, 255, 255, 0.22)",
      linecolor: "#313342",
      tickfont: { color: "#d5d8e6", size: 11 },
      titlefont: { color: "#f0eef6", size: 12 },
    };

    if (showSpectrogram) {
      return {
        height: 650,
        shapes,
        legend: { orientation: "h", y: 1.03, yanchor: "bottom", font: { color: "#eceef4" } },
        xaxis: { title: "Time (s)", anchor: "y4", ...axisChrome },
        yaxis: { domain: [0.76, 0.98], title: "Amp", ...axisChrome },
        yaxis2: { domain: [0.50, 0.72], title: "Hz", ...axisChrome },
        yaxis3: { domain: [0.26, 0.46], title: "Fused", range: [0, 1.05], ...axisChrome },
        yaxis4: { domain: [0.0, 0.22], title: "Det Z", ...axisChrome },
      };
    }

    return {
      height: 530,
      shapes,
      legend: { orientation: "h", y: 1.03, yanchor: "bottom", font: { color: "#eceef4" } },
      xaxis: { title: "Time (s)", anchor: "y3", ...axisChrome },
      yaxis: { domain: [0.68, 0.98], title: "Amp", ...axisChrome },
      yaxis2: { domain: [0.35, 0.62], title: "Fused", range: [0, 1.05], ...axisChrome },
      yaxis3: { domain: [0.0, 0.30], title: "Det Z", ...axisChrome },
    };
  }, [report, showSpectrogram, activeRegionId]);

  return (
    <div className="app-shell">
      <header className="header-bar">
        <div className="brand">
          <h1>SONAR — Audio Integrity Forensics</h1>
          <p>Tampering, Splicing, Digital-Silence & Copy-Move Localization</p>
        </div>
        {benchmark?.available && (
          <button className="btn" onClick={() => setShowBenchmark((s) => !s)}>
            {showBenchmark ? "Hide Layer 5A Benchmark" : "Show Layer 5A Benchmark"}
          </button>
        )}
      </header>

      {showBenchmark && benchmark?.available && benchmark.overall && (
        <section className="card">
          <strong>
            Offline Ground-Truth Benchmark ({benchmark.overall.total_files} files, ±
            {Math.round((benchmark.boundary_tolerance_sec ?? 0.25) * 1000)} ms tolerance)
          </strong>
          <div className="meta-chips" style={{ marginTop: 8 }}>
            <span className="meta-chip">
              Accuracy: <strong>{(benchmark.overall.accuracy * 100).toFixed(1)}%</strong>
            </span>
            <span className="meta-chip">
              F1: <strong>{benchmark.overall.f1.toFixed(3)}</strong>
            </span>
            <span className="meta-chip">
              Clean FPR: <strong>{((benchmark.overall.clean_fpr ?? 0) * 100).toFixed(1)}%</strong>
            </span>
            <span className="meta-chip">
              Mean IoU: <strong>{(benchmark.overall.mean_interval_iou ?? 0).toFixed(3)}</strong>
            </span>
          </div>
          {benchmark.by_tamper_type && (
            <table className="bench-table">
              <thead>
                <tr>
                  <th>Tamper Type</th>
                  <th>Files</th>
                  <th>Recall / FPR</th>
                  <th>Boundary Recall</th>
                  <th>Mean IoU</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(benchmark.by_tamper_type).map(([tType, m]) => (
                  <tr key={tType}>
                    <td>{tType}</td>
                    <td>{m.total_files}</td>
                    <td>
                      {m.tampered_files > 0
                        ? `${(m.recall * 100).toFixed(1)}% recall`
                        : `${((m.clean_fpr ?? 0) * 100).toFixed(1)}% FPR`}
                    </td>
                    <td>{m.boundary_recall !== null ? m.boundary_recall.toFixed(3) : "—"}</td>
                    <td>{m.mean_interval_iou !== null ? m.mean_interval_iou.toFixed(3) : "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </section>
      )}

      <section className="card">
        <div
          className={`upload-zone ${dragActive ? "drag-active" : ""}`}
          onClick={() => fileInputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragActive(false);
            const f = e.dataTransfer.files?.[0];
            if (f) analyzeFile(f);
          }}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".wav,.flac,.ogg,.mp3"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) analyzeFile(f);
            }}
          />
          <div>
            <strong>{loading ? "Analyzing audio..." : "Drop audio file here or click to upload"}</strong>
          </div>
          <div style={{ fontSize: "0.8rem", color: "var(--muted)", marginTop: 4 }}>
            Supports WAV, FLAC, OGG, and MP3 (native sample rate preserved)
          </div>
        </div>

        <div className="sensitivity-bar">
          <span style={{ fontSize: "0.82rem", color: "var(--muted)" }}>
            Detection Sensitivity:{" "}
            <strong style={{ color: "var(--text)" }}>
              {sensitivity === "strict"
                ? "Strict (Fewest False Alarms)"
                : sensitivity === "high"
                ? "High (Catches Subtle Crossfades)"
                : "Balanced (Recommended)"}
            </strong>
          </span>
          <div className="seg-group" role="group" aria-label="Detection Sensitivity">
            {(["strict", "balanced", "high"] as const).map((mode) => (
              <button
                key={mode}
                type="button"
                disabled={loading}
                className={`seg-btn ${sensitivity === mode ? "active" : ""}`}
                onClick={() => {
                  setSensitivity(mode);
                  if (lastFileRef.current) {
                    analyzeFile(lastFileRef.current, mode, audioUrl);
                  }
                }}
              >
                {mode === "strict" ? "Strict" : mode === "balanced" ? "Balanced" : "High"}
              </button>
            ))}
          </div>
        </div>
      </section>

      {error && <div className="error-banner">{error}</div>}

      {history.length > 0 && (
        <section className="card">
          <div className="history-header">
            <strong style={{ fontSize: "0.92rem" }}>
              Recent Checks (Last {history.length} of {MAX_HISTORY_ITEMS})
            </strong>
            <button className="btn" onClick={clearHistory}>
              Clear History
            </button>
          </div>
          <div className="history-list">
            {history.map((entry) => {
              const r = entry.report;
              const isActive = entry.id === activeHistoryId;
              return (
                <button
                  key={entry.id}
                  className={`history-item ${isActive ? "active" : ""}`}
                  onClick={() => selectHistoryEntry(entry)}
                >
                  <div className="history-top">
                    <span className="history-filename" title={r.metadata.filename}>
                      {r.metadata.filename}
                    </span>
                    <span className={verdictClass(r.summary.verdict)} style={{ padding: "2px 8px", fontSize: "0.72rem" }}>
                      {r.summary.verdict}
                    </span>
                  </div>
                  <div className="history-meta">
                    <span>
                      Score {r.summary.suspicion_score.toFixed(1)} · {r.summary.suspicious_region_count} region
                      {r.summary.suspicious_region_count === 1 ? "" : "s"}
                    </span>
                    <span>{entry.checkedAt}</span>
                  </div>
                </button>
              );
            })}
          </div>
        </section>
      )}

      {report && (
        <>
          <section className="card">
            <div className="verdict-row">
              <div style={{ display: "flex", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
                <span className={verdictClass(report.summary.verdict)}>{report.summary.verdict}</span>
                <span>
                  Suspicion Score: <strong>{report.summary.suspicion_score.toFixed(1)} / 100</strong>
                </span>
                <span style={{ color: "var(--muted)", fontSize: "0.88rem" }}>
                  ({report.summary.suspicious_region_count} region
                  {report.summary.suspicious_region_count === 1 ? "" : "s"} flagged)
                </span>
              </div>

              <div className="meta-chips">
                <span className="meta-chip">
                  File: <strong>{report.metadata.filename}</strong>
                </span>
                <span className="meta-chip">
                  Format:{" "}
                  <strong>
                    {report.metadata.audio_format} ({report.metadata.is_lossy ? "Lossy" : "Lossless"})
                  </strong>
                </span>
                <span className="meta-chip">
                  SR: <strong>{report.metadata.sample_rate} Hz</strong>
                </span>
                <span className="meta-chip">
                  Duration: <strong>{report.metadata.duration_sec.toFixed(2)} s</strong>
                </span>
                <span className="meta-chip">
                  Ch: <strong>{report.metadata.channels}</strong>
                </span>
                {report.diagnostics.is_heavily_clipped && (
                  <span className="meta-chip" style={{ color: "#f59e0b" }}>
                    Clipped Audio
                  </span>
                )}
              </div>
            </div>

            {audioUrl && (
              <div className="player-bar" style={{ marginTop: 12 }}>
                <audio ref={audioRef} controls src={audioUrl} />
              </div>
            )}
            <p style={{ margin: "10px 0 0", fontSize: "0.86rem", color: "var(--text)" }}>
              {explainVerdict(report.summary.verdict, report.summary.suspicious_region_count)}
            </p>
          </section>

          <section className="card">
            <div className="tabs-row">
              <strong style={{ fontSize: "0.95rem" }}>
                Forensic Signal Timeline (click any point to seek audio)
              </strong>
              <div className="detector-toggles">
                <label>
                  <input
                    type="checkbox"
                    checked={showSpectrogram}
                    onChange={(e) => setShowSpectrogram(e.target.checked)}
                  />
                  Spectrogram
                </label>
                {Object.keys(enabledDetectors).map((name) => (
                  <label key={name}>
                    <input
                      type="checkbox"
                      checked={enabledDetectors[name]}
                      onChange={(e) =>
                        setEnabledDetectors((prev) => ({ ...prev, [name]: e.target.checked }))
                      }
                    />
                    <span style={{ color: DETECTOR_COLORS[name] }}>{name}</span>
                  </label>
                ))}
              </div>
            </div>

            <PlotlyChart
              data={plotData}
              layout={plotLayout}
              onPointClick={(tSec) => seekAudioTo(Math.max(0, tSec - 0.3))}
            />
          </section>

          <section className="card">
            <strong style={{ fontSize: "0.95rem" }}>
              Flagged Regions ({report.suspicious_regions.length})
            </strong>
            {report.suspicious_regions.length === 0 ? (
              <p style={{ color: "var(--muted)", fontSize: "0.86rem", margin: "8px 0 0" }}>
                No suspicious tampering regions detected above threshold.
              </p>
            ) : (
              <div className="regions-grid">
                {report.suspicious_regions.map((r) => {
                  const info = explainRegion(r);
                  const techOpen = Boolean(expandedTechIds[r.region_id]);
                  return (
                    <div
                      key={r.region_id}
                      className={`region-card ${r.region_id === activeRegionId ? "active" : ""}`}
                    >
                      <div className="region-head">
                        <span>
                          #{r.region_id} · {info.plainTitle}
                        </span>
                        <span style={{ color: "var(--muted)" }}>{(r.confidence * 100).toFixed(0)}% conf</span>
                      </div>
                      <div style={{ fontSize: "0.82rem", color: "#c8bff8", marginTop: 4, fontWeight: 600 }}>
                        {r.t_start.toFixed(2)}s – {r.t_end.toFixed(2)}s
                      </div>
                      <p className="region-notes" style={{ color: "var(--muted)" }}>
                        {info.plainSummary}
                      </p>
                      <div className="sample-pills">
                        {info.detectorDetails.map((d) => (
                          <span
                            key={d.key}
                            className="meta-chip"
                            style={{ fontSize: "0.72rem" }}
                            title={d.technicalDetail}
                          >
                            {d.plainLabel}
                          </span>
                        ))}
                      </div>
                      <div className="region-actions">
                        <button
                          type="button"
                          className="btn btn-small btn-primary"
                          onClick={() => {
                            setActiveRegionId(r.region_id);
                            seekAudioTo(Math.max(0, r.t_start - 0.5));
                          }}
                        >
                          Listen Here
                        </button>
                        <button
                          type="button"
                          className="btn btn-small"
                          title={info.technicalSummary}
                          onClick={() =>
                            setExpandedTechIds((prev) => ({
                              ...prev,
                              [r.region_id]: !prev[r.region_id],
                            }))
                          }
                        >
                          {techOpen ? "Hide Technical Details" : "Technical Explanation"}
                        </button>
                      </div>
                      {techOpen && (
                        <div className="tech-drawer">
                          <div>
                            <strong>Engine Details:</strong> <code>{r.region_type}</code> · peak{" "}
                            <code>{r.peak_time.toFixed(3)}s</code> — {info.technicalSummary}
                          </div>
                          <ul>
                            {info.detectorDetails.map((d) => (
                              <li key={d.key}>{d.technicalDetail}</li>
                            ))}
                          </ul>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
};
