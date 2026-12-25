import React, { useEffect, useRef } from "react";
import Plotly from "plotly.js-dist-min";

interface PlotlyChartProps {
  data: Plotly.Data[];
  layout: Partial<Plotly.Layout>;
  onPointClick?: (timeSec: number) => void;
  className?: string;
}

export const PlotlyChart: React.FC<PlotlyChartProps> = ({
  data,
  layout,
  onPointClick,
  className,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const mergedLayout: Partial<Plotly.Layout> = {
      paper_bgcolor: "#0f172a",
      plot_bgcolor: "#0f172a",
      font: { color: "#cbd5e1", family: "Inter, system-ui, sans-serif", size: 12 },
      margin: { l: 54, r: 22, t: 26, b: 40 },
      ...layout,
    };

    const config: Partial<Plotly.Config> = {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ["lasso2d", "select2d"],
    };

    Plotly.react(el, data, mergedLayout, config);

    const handleClick = (evt: Plotly.PlotMouseEvent) => {
      if (!onPointClick || !evt.points || evt.points.length === 0) return;
      const xVal = evt.points[0].x;
      if (typeof xVal === "number" && Number.isFinite(xVal)) {
        onPointClick(xVal);
      }
    };

    const plotEl = el as unknown as {
      on?: (event: string, cb: (evt: Plotly.PlotMouseEvent) => void) => void;
      removeAllListeners?: (event: string) => void;
    };
    plotEl.removeAllListeners?.("plotly_click");
    plotEl.on?.("plotly_click", handleClick);

    return () => {
      plotEl.removeAllListeners?.("plotly_click");
    };
  }, [data, layout, onPointClick]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => {
      Plotly.Plots.resize(el);
    });
    ro.observe(el);
    return () => {
      ro.disconnect();
      Plotly.purge(el);
    };
  }, []);

  return <div ref={containerRef} className={className ?? "plotly-host"} />;
};
