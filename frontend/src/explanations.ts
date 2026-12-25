import type { SuspiciousRegion } from "./types";

export interface RegionExplanation {
  plainTitle: string;
  plainSummary: string;
  technicalSummary: string;
  detectorDetails: Array<{ key: string; plainLabel: string; technicalDetail: string }>;
}

const DETECTOR_EXPLANATIONS: Record<string, { plainLabel: string; technicalDetail: string }> = {
  lpc_residual: {
    plainLabel: "Waveform break",
    technicalDetail:
      "LPC Residual: Autoregressive linear-prediction error spiked sharply, indicating an unsmoothed sample or phase discontinuity.",
  },
  energy_silence: {
    plainLabel: "Zero-noise gap",
    technicalDetail:
      "Energy & Flatline Check: Within-frame standard deviation collapsed near zero (std <= 1.5e-5) while active audio exists on both sides.",
  },
  spectral_flux: {
    plainLabel: "Tone / hiss shift",
    technicalDetail:
      "STFT Spectral Flux: Log-magnitude frequency distribution (including upper bands > sr/4) shifted abruptly between adjacent frames.",
  },
  mfcc_divergence: {
    plainLabel: "Voice / room change",
    technicalDetail:
      "MFCC Window Divergence: Cosine distance between left and right active-speech cepstral windows spiked across this boundary.",
  },
  isolation_forest: {
    plainLabel: "Different audio environment",
    technicalDetail:
      "Isolation Forest: Unsupervised anomaly model scored this segment outside the recording's dominant acoustic feature cluster.",
  },
  copy_move: {
    plainLabel: "Duplicated segment",
    technicalDetail:
      "Copy-Move Correlation: Log-Mel diagonal self-similarity + FFT Normalized Cross-Correlation (NCC) matched this block to an earlier timestamp.",
  },
  pitch_continuity: {
    plainLabel: "Pitch / voice jump",
    technicalDetail:
      "Pitch & Timbre Continuity: Fundamental frequency (F0 semitones) and vocal-tract timbre shifted sharply across smoothed speech frames.",
  },
  ml_boundary_classifier: {
    plainLabel: "AI pattern match",
    technicalDetail:
      "ML Boundary Classifier: Trained gradient-boosted model scored multi-detector temporal interactions as a high-probability splice boundary.",
  },
};

export function explainVerdict(verdict: string, regionCount: number): string {
  const v = verdict.toLowerCase();
  if (v.includes("high")) {
    return `Strong signs of audio editing were found across ${regionCount} flagged spot${regionCount === 1 ? "" : "s"}. Click any card below to listen to that exact moment.`;
  }
  if (v.includes("moderate")) {
    return `Noticeable audio changes were found at ${regionCount} spot${regionCount === 1 ? "" : "s"} that could indicate cutting or splicing. Listen closely around the flagged timestamps.`;
  }
  if (v.includes("low")) {
    return `Minor unusual audio shifts were noticed (${regionCount} spot${regionCount === 1 ? "" : "s"}). This can happen from strong spoken consonants or subtle edits.`;
  }
  return "No clear signs of cutting, splicing, cloned segments, or artificial silence were detected.";
}

export function explainRegion(region: SuspiciousRegion): RegionExplanation {
  const detectorDetails = region.evidence.map((key) => ({
    key,
    plainLabel: DETECTOR_EXPLANATIONS[key]?.plainLabel ?? key,
    technicalDetail:
      DETECTOR_EXPLANATIONS[key]?.technicalDetail ?? `${key}: Exceeded forensic threshold.`,
  }));

  if (region.region_type === "digital_silence") {
    return {
      plainTitle: "Artificial Dead Silence",
      plainSummary:
        "This section drops to pure digital zero with zero room noise. Real microphones always pick up faint background sound, so audio here may have been muted or erased.",
      technicalSummary: region.notes,
      detectorDetails,
    };
  }

  if (region.region_type === "copy_move") {
    const match = region.notes.match(/source\s+([0-9.]+s[–-][0-9.]+s)/i);
    const sourceSpan = match ? match[1] : "an earlier part of this file";
    return {
      plainTitle: "Repeated / Copy-Pasted Audio",
      plainSummary: `This section is nearly an exact copy of ${sourceSpan}. Someone may have copied earlier audio and pasted it over this spot.`,
      technicalSummary: region.notes,
      detectorDetails,
    };
  }

  if (region.region_type === "splice_interval") {
    return {
      plainTitle: "Inserted or Replaced Segment",
      plainSummary:
        "The voice tone, background noise, or room sound changes noticeably across this span—suggesting a clip from another moment or recording may have been inserted.",
      technicalSummary: region.notes,
      detectorDetails,
    };
  }

  return {
    plainTitle: "Sudden Cut or Audio Jump",
    plainSummary:
      "The sound wave and tone shift abruptly at this timestamp, which often happens when part of a recording is cut out or two clips are joined together.",
    technicalSummary: region.notes,
    detectorDetails,
  };
}
