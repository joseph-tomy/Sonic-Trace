export interface AudioMetadata {
  filename: string;
  audio_format: string;
  subtype: string;
  sample_rate: number;
  frames: number;
  channels: number;
  duration_sec: number;
  is_lossy: boolean;
  file_size_bytes: number;
}

export interface SignalDiagnostics {
  raw_peak: number;
  raw_rms: number;
  dc_offset: number;
  clipping_ratio: number;
  non_finite_count: number;
  is_near_silent: boolean;
  is_heavily_clipped: boolean;
}

export interface SuspiciousRegion {
  region_id: number;
  region_type: string;
  t_start: number;
  t_end: number;
  peak_time: number;
  confidence: number;
  evidence: string[];
  notes: string;
}

export interface AnalysisSummary {
  verdict: "Clean" | "Low Suspicion" | "Moderate Suspicion" | "High Suspicion" | string;
  suspicion_score: number;
  suspicious_region_count: number;
  primary_indicators: string[];
}

export interface AnalysisTimeline {
  times_sec: number[];
  waveform_envelope: number[];
  fused_boundary_score: number[];
  fused_region_score: number[];
  detector_scores: Record<string, number[]>;
}

export interface SpectrogramData {
  times_sec: number[];
  freqs_hz: number[];
  z_db: number[][];
}

export interface AnalysisResponse {
  metadata: AudioMetadata;
  diagnostics: SignalDiagnostics;
  summary: AnalysisSummary;
  suspicious_regions: SuspiciousRegion[];
  timeline: AnalysisTimeline;
  spectrogram: SpectrogramData;
}

export interface HistoryEntry {
  id: string;
  checkedAt: string;
  report: AnalysisResponse;
  audioUrl?: string | null;
  file?: File | null;
}

export interface AggregateMetrics {
  total_files: number;
  tampered_files: number;
  clean_files: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  clean_fpr: number | null;
  boundary_recall: number | null;
  mean_boundary_error_ms: number | null;
  mean_interval_iou: number | null;
  mean_frame_f1: number | null;
  mean_runtime_sec: number;
}

export interface BenchmarkResponse {
  available: boolean;
  total_runtime_sec?: number;
  boundary_tolerance_sec?: number;
  overall?: AggregateMetrics;
  by_tamper_type?: Record<string, AggregateMetrics>;
  by_format?: Record<string, AggregateMetrics>;
}
