"use client";

import { Chart } from "./chart";
import { useApi } from "../lib/api";
import { Card } from "./ui/card";

export const labels = ["positive", "neutral", "negative"] as const;
export type Label = typeof labels[number];
export const names = { positive: "Tích cực", neutral: "Trung lập", negative: "Tiêu cực" };
export const colors = { positive: "#15866e", neutral: "#5782bf", negative: "#db5b65" };
type Counts = Record<Label, number>;
type OverviewResponse = {
  total: number;
  labels: Counts;
  positive_ratio: number | null;
  macro_f1: number | null;
  word_length_distribution: { words: number; count: number }[];
};
type SentimentResponse = { labels: Counts; by_source: { source: string; actual_label: Label; count: number }[] };
type Trend = { day: string; actual_label: Label; count: number };
const number = new Intl.NumberFormat("vi-VN");
const percent = new Intl.NumberFormat("vi-VN", { style: "percent", maximumFractionDigits: 2 });

export function Metric({ title, value }: { title: string; value: string }) {
  return <Card className="panel block gap-0 p-5 text-[var(--foreground)] shadow-none"><div className="muted text-sm">{title}</div><div className="mt-3 text-2xl font-semibold tabular-nums">{value}</div></Card>;
}

export function Overview({ filter, dark }: { filter: string; dark: boolean }) {
  const overview = useApi<OverviewResponse>(`overview?${filter}`);
  const sentiment = useApi<SentimentResponse>(`sentiment/distribution?${filter}`);
  const trends = useApi<Trend[]>(`sentiment/trends?${filter}`);
  if (overview.isPending || sentiment.isPending || trends.isPending) return <div className="panel h-52 animate-pulse p-5" role="status">Đang tải dữ liệu…</div>;
  if (overview.isError || sentiment.isError || trends.isError) {
    return <div className="panel p-5" role="alert">{(overview.error ?? sentiment.error ?? trends.error)?.message}</div>;
  }
  const data = overview.data;
  const bySource = sentiment.data.by_source;
  const sources = Array.from(new Set(bySource.map(row => row.source)));
  const days = Array.from(new Set(trends.data.map(row => row.day)));
  const trendCounts = new Map(trends.data.map(row => [`${row.day}/${row.actual_label}`, row.count]));
  const sentimentData = labels.map(label => ({ name: names[label], value: data.labels[label], itemStyle: { color: colors[label] } }));
  return <>
    <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 xl:grid-cols-6">
      <Metric title="Tổng văn bản" value={number.format(data.total)} />
      {labels.map(label => <Metric key={label} title={names[label]} value={number.format(data.labels[label])} />)}
      <Metric title="Tỷ lệ tích cực" value={data.positive_ratio === null ? "—" : percent.format(data.positive_ratio)} />
      <Metric title="Macro F1 · tập test" value={data.macro_f1 === null ? "—" : percent.format(data.macro_f1)} />
    </div>
    {data.total === 0 && <section className="panel p-5 muted">Không có văn bản phù hợp với bộ lọc.</section>}
    {data.total > 0 && <div className="grid gap-4 xl:grid-cols-2">
      {sentimentData.some(item => item.value > 0) && <>
        <Chart dark={dark} title="Tỷ trọng cảm xúc" option={{
          tooltip: { trigger: "item", formatter: "{b}: {c} ({d}%)" }, legend: { bottom: 0 },
          series: [{ type: "pie", radius: ["48%", "73%"], center: ["50%", "44%"], label: { show: false }, data: sentimentData }],
        }} />
        <Chart dark={dark} title="Số văn bản theo nhãn" option={{
          tooltip: { trigger: "axis" }, xAxis: { type: "category", data: labels.map(label => names[label]) },
          yAxis: { type: "value" }, series: [{ type: "bar", data: sentimentData }],
        }} />
      </>}
      {sources.length > 0 && <Chart dark={dark} title="Cảm xúc theo nền tảng" option={{
        tooltip: { trigger: "axis" }, legend: { bottom: 0 }, grid: { bottom: 65 },
        xAxis: { type: "category", data: sources }, yAxis: { type: "value" },
        series: labels.map(label => ({
          name: names[label], type: "bar", stack: "counts", itemStyle: { color: colors[label] },
          data: sources.map(source => bySource.find(row => row.source === source && row.actual_label === label)?.count ?? 0),
        })),
      }} />}
      {days.length > 0 && <Chart dark={dark} title="Xu hướng cảm xúc theo ngày" option={{
        tooltip: { trigger: "axis" }, legend: { bottom: 0 }, grid: { bottom: 65 },
        xAxis: { type: "category", data: days }, yAxis: { type: "value" },
        series: labels.map(label => ({
          name: names[label], type: "line", showSymbol: false, itemStyle: { color: colors[label] },
          data: days.map(day => trendCounts.get(`${day}/${label}`) ?? 0),
        })),
      }} />}
      <Chart dark={dark} title="Phân bố độ dài văn bản" option={{
        tooltip: { trigger: "axis" }, xAxis: { type: "category", name: "Số từ", data: data.word_length_distribution.map(row => row.words) },
        yAxis: { type: "value" }, series: [{ type: "bar", itemStyle: { color: "#5681d3" }, data: data.word_length_distribution.map(row => row.count) }],
      }} />
    </div>}
  </>;
}
