"use client";

import { useMemo } from "react";
import { Chart } from "./chart";
import { colors, labels, names, type Label } from "./overview";

type ChartRow = { analysis_text: string; label: Label; confidence: number; published_at: string | null };
const confidenceRanges = Array.from({ length: 10 }, (_, index) => `${index * 10}–${(index + 1) * 10}%`);
const lengthRanges = ["0–5 từ", "6–10 từ", "11–20 từ", "21–50 từ", "Trên 50 từ"];

function lengthBucket(count: number) {
  if (count <= 5) return 0;
  if (count <= 10) return 1;
  if (count <= 20) return 2;
  if (count <= 50) return 3;
  return 4;
}

function summarize(rows: ChartRow[]) {
  const confidence = new Array<number>(10).fill(0);
  const lengths = { positive: [0, 0, 0, 0, 0], neutral: [0, 0, 0, 0, 0], negative: [0, 0, 0, 0, 0] };
  const months = new Map<string, Record<Label, number>>();
  for (const row of rows) {
    if (Number.isFinite(row.confidence) && row.confidence >= 0 && row.confidence <= 1) {
      confidence[Math.min(9, Math.floor(row.confidence * 10))] += 1;
    }
    const words = row.analysis_text?.match(/\S+/gu)?.length ?? 0;
    lengths[row.label][lengthBucket(words)] += 1;
    const month = row.published_at?.match(/^\d{4}-(?:0[1-9]|1[0-2])(?=-)/)?.[0];
    if (month) {
      const counts = months.get(month) ?? { positive: 0, neutral: 0, negative: 0 };
      counts[row.label] += 1;
      months.set(month, counts);
    }
  }
  const orderedMonths = Array.from(months.keys()).sort().slice(-12);
  const heatmap = labels.flatMap((label, y) => orderedMonths.map((month, x) => [x, y, months.get(month)![label]]));
  return { confidence, lengths, orderedMonths, heatmap };
}

export function YouTubeResultCharts({ rows, dark }: { rows: ChartRow[]; dark: boolean }) {
  const { confidence, lengths, orderedMonths, heatmap } = useMemo(() => summarize(rows), [rows]);
  const maxCount = Math.max(1, ...heatmap.map(point => point[2]));
  const formatMonth = (month: string) => `${month.slice(5)}/${month.slice(0, 4)}`;
  return <>
    <Chart title="Phân bố độ tin cậy của PhoBERT" dark={dark} option={{
      tooltip: { trigger: "axis" }, grid: { left: 48, right: 16, bottom: 64, containLabel: true },
      xAxis: { type: "category", data: confidenceRanges, axisLabel: { interval: 0, rotate: 35 } },
      yAxis: { type: "value", name: "Bình luận", minInterval: 1 },
      series: [{ type: "bar", name: "Bình luận", data: confidence, itemStyle: { color: "#4b76cd" } }],
    }}/>
    <Chart title="Số từ sau lọc theo cảm xúc" dark={dark} option={{
      tooltip: { trigger: "axis" }, legend: { bottom: 0 }, grid: { left: 48, right: 16, bottom: 65, containLabel: true },
      xAxis: { type: "category", data: lengthRanges, axisLabel: { interval: 0, rotate: 22 } },
      yAxis: { type: "value", name: "Bình luận", minInterval: 1 },
      series: labels.map(label => ({
        type: "bar", name: names[label], stack: "length", data: lengths[label], itemStyle: { color: colors[label] },
      })),
    }}/>
    {orderedMonths.length > 0 && <Chart title="Bản đồ nhiệt cảm xúc · 12 tháng có dữ liệu gần nhất" dark={dark} option={{
      tooltip: {
        trigger: "item",
        formatter: params => {
          const value = (Array.isArray(params) ? params[0] : params)?.value;
          if (!Array.isArray(value)) return "";
          const [x, y, count] = value.map(Number);
          return `${formatMonth(orderedMonths[x])} · ${names[labels[y]]}<br/>${count.toLocaleString("vi-VN")} bình luận`;
        },
      },
      grid: { left: 68, right: 16, bottom: 80, containLabel: true },
      xAxis: { type: "category", data: orderedMonths.map(formatMonth), axisLabel: { rotate: 35 } },
      yAxis: { type: "category", data: labels.map(label => names[label]) },
      visualMap: {
        min: 0, max: maxCount, orient: "horizontal", left: "center", bottom: 0,
        inRange: { color: ["#eff6ff", "#93b9f7", "#265aa5"] },
      },
      series: [{ type: "heatmap", data: heatmap }],
    }}/>}
  </>;
}
