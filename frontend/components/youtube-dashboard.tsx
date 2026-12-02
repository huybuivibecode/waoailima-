"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { Download, Moon, Play, Square, Sun, Youtube } from "lucide-react";
import { Chart } from "./chart";
import { colors, labels, Metric, names, type Label } from "./overview";
import { request } from "../lib/api";
import { YouTubeResultCharts } from "./youtube-result-charts";

type Comment = {
  id: string;
  text: string;
  published_at: string | null;
  video_id: string;
  video_title: string;
  label: Label;
  confidence: number;
  processed_text: string;
  analysis_text: string;
};
type AnalysisEvent =
  | { type: "video"; video_id: string; current: number; total: number }
  | { type: "batch"; rows: Comment[] }
  | { type: "notice" | "error"; video_id: string; message: string }
  | { type: "done" | "heartbeat" };
const formatNumber = (value: number) => value.toLocaleString("vi-VN");
const formatPercent = (value: number) => value.toLocaleString("vi-VN", { style: "percent", maximumFractionDigits: 1 });

export function YouTubeDashboard() {
  const [dark, setDark] = useState(false);
  const [links, setLinks] = useState("");
  const [limit, setLimit] = useState(300);
  const [rows, setRows] = useState<Comment[]>([]);
  const [messages, setMessages] = useState<string[]>([]);
  const [status, setStatus] = useState("");
  const [running, setRunning] = useState(false);
  const [tab, setTab] = useState("overview");
  const controller = useRef<AbortController | null>(null);
  useEffect(() => () => controller.current?.abort(), []);

  async function importLinks(file: File | undefined) {
    if (!file) return;
    try {
      if (file.size > 100_000) throw new Error("Tệp link tối đa 100 KB.");
      const urls = (await file.text()).match(/https?:\/\/[^\s"',;<>]+/gi) ?? [];
      if (!urls.length) throw new Error("Không tìm thấy link trong tệp đã chọn.");
      setLinks(previous => [...new Set([...previous.split(/\r?\n/).map(line => line.trim()).filter(Boolean), ...urls])].join("\n"));
      setMessages([]);
    } catch (error) {
      setMessages([error instanceof Error ? error.message : "Không thể đọc danh sách link."]);
    }
  }

  async function run() {
    const urls = links.split(/\r?\n/).map(value => value.trim()).filter(Boolean);
    if (!urls.length || controller.current) return;
    const abort = new AbortController();
    controller.current = abort;
    setRunning(true);
    setRows([]);
    setMessages([]);
    setTab("overview");
    setStatus("Đang kết nối YouTube…");
    let completed = false;
    let processed = 0;
    let warnings = 0;
    try {
      const response = await request("youtube/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ links: urls, comments_per_video: limit }),
        signal: abort.signal,
      });
      if (!response.body) throw new Error("Không nhận được luồng kết quả.");
      const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
      let pending = "";
      try {
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          const lines = (pending + value).split("\n");
          pending = lines.pop() ?? "";
          for (const line of lines) {
            if (!line.trim()) continue;
            const event: AnalysisEvent = JSON.parse(line);
            if (event.type === "batch") {
              processed += event.rows.length;
              setRows(previous => [...previous, ...event.rows]);
            } else if (event.type === "video") {
              setStatus(`Đang phân tích video ${event.current}/${event.total}…`);
            } else if (event.type === "notice" || event.type === "error") {
              warnings += 1;
              setMessages(previous => [...previous, `${event.video_id} · ${event.message}`]);
            } else if (event.type === "done") {
              completed = true;
            }
          }
        }
      } finally {
        reader.releaseLock();
      }
      if (!completed) throw new Error("Kết nối bị gián đoạn. Kết quả đã nhận vẫn có thể xuất CSV.");
      setStatus(processed ? `Đã phân tích ${formatNumber(processed)} bình luận${warnings ? " · một số video cần kiểm tra" : ""}.` : "Lượt chạy kết thúc mà chưa có kết quả.");
    } catch (error) {
      setStatus(abort.signal.aborted ? "Đã dừng. Kết quả đã nhận vẫn có thể xuất CSV." : "");
      if (!abort.signal.aborted) {
        const message = error instanceof TypeError
          ? (processed ? "Mất kết nối trong lúc phân tích. Bạn vẫn có thể tải kết quả đã nhận." : "Không nhận được kết quả từ máy chủ phân tích. Bạn có thể thử lại.")
          : error instanceof Error ? error.message : "Không thể phân tích.";
        setMessages(previous => [...previous, message]);
      }
    } finally {
      controller.current = null;
      setRunning(false);
    }
  }

  return <main className="min-h-screen bg-[var(--background)] text-[var(--foreground)]" data-theme={dark ? "dark" : "light"}>
    <header className="border-b border-[var(--border)] bg-[var(--card)]">
      <div className="mx-auto flex max-w-7xl items-center justify-between px-5 py-4 sm:px-8">
        <div className="flex items-center gap-3 font-semibold"><Youtube size={23} className="text-[var(--accent)]"/> Sentiment Lab</div>
        <button className="control" aria-label={dark ? "Chế độ sáng" : "Chế độ tối"} onClick={() => setDark(value => !value)}>{dark ? <Sun size={18}/> : <Moon size={18}/>}</button>
      </div>
    </header>
    <div className="mx-auto grid max-w-7xl gap-5 p-5 sm:p-8">
      <div><h1 className="text-3xl font-semibold tracking-tight">Phân tích bình luận YouTube</h1><p className="muted mt-2">Lấy bình luận công khai và dùng PhoBERT để phân loại cảm xúc.</p></div>
      <form className="panel grid gap-4 p-5" onSubmit={event => { event.preventDefault(); void run(); }}>
        <label className="grid gap-2 font-medium">Link YouTube
          <textarea className="field min-h-28 resize-y font-normal" placeholder="Dán mỗi link trên một dòng" value={links} onChange={event => setLinks(event.target.value)} required maxLength={12000} disabled={running}/>
        </label>
        <label className="grid w-fit gap-2 text-sm font-medium">Hoặc tải danh sách link (.txt, .csv)
          <input className="field max-w-full font-normal" type="file" accept=".txt,.csv,text/plain,text/csv" disabled={running} onChange={event => {
            void importLinks(event.target.files?.[0]);
            event.target.value = "";
          }}/>
        </label>
        <div className="flex flex-wrap items-end gap-4">
          <label className="grid gap-2 font-medium">Bình luận tối đa mỗi video
            <input className="field w-40 font-normal" type="number" min={1} max={1000} required value={limit || ""} disabled={running} onChange={event => setLimit(Number(event.target.value))}/>
          </label>
          <button className="control border-transparent bg-[var(--accent-soft)] font-medium text-[var(--accent)]" disabled={running || !links.trim()}><Play size={17}/>Bắt đầu phân tích</button>
          {running && <button type="button" className="control" onClick={() => controller.current?.abort()}><Square size={16}/>Dừng</button>}
        </div>
        {status && <p role="status" className="muted">{status}{running && rows.length > 0 ? ` Đã nhận ${formatNumber(rows.length)} bình luận.` : ""}</p>}
        {messages.length > 0 && <ul role="alert" className="grid gap-1 text-sm text-red-600 dark:text-red-300">{messages.map((message, index) => <li key={index}>{message}</li>)}</ul>}
      </form>
      {!rows.length && !running && <p className="panel p-5 muted">Kết quả của các video bạn gửi sẽ xuất hiện tại đây.</p>}
      {rows.length > 0 && <>
        <nav className="flex flex-wrap gap-2" aria-label="Kết quả phân tích">
          {[["overview", "Tổng quan"], ["text", "Word Cloud"], ["comments", "Bình luận"]].map(([id, label]) =>
            <button key={id} aria-current={id === tab ? "page" : undefined} className="control" onClick={() => setTab(id)}>{label}</button>
          )}
        </nav>
        {tab === "overview" && <Results rows={rows} dark={dark}/>}
        {tab === "text" && <LiveWordCloud rows={rows}/>}
        {tab === "comments" && <Comments rows={rows}/>}
      </>}
    </div>
  </main>;
}

function Results({ rows, dark }: { rows: Comment[]; dark: boolean }) {
  const counts = { positive: 0, neutral: 0, negative: 0 };
  const videos = new Map<string, typeof counts>();
  const dates = new Map<string, typeof counts>();
  for (const row of rows) {
    counts[row.label] += 1;
    const video = videos.get(row.video_id) ?? { positive: 0, neutral: 0, negative: 0 };
    video[row.label] += 1;
    videos.set(row.video_id, video);
    if (row.published_at) {
      const day = row.published_at.slice(0, 10);
      const date = dates.get(day) ?? { positive: 0, neutral: 0, negative: 0 };
      date[row.label] += 1;
      dates.set(day, date);
    }
  }
  const dated = [...dates].sort(([a], [b]) => a.localeCompare(b));
  const titles = new Map(rows.map(row => [row.video_id, row.video_title]));
  const videoEntries = [...videos];
  return <>
    <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
      <Metric title="Tổng bình luận" value={formatNumber(rows.length)}/>
      {labels.map(label => <Metric key={label} title={`${names[label]} · ${formatPercent(counts[label] / rows.length)}`} value={formatNumber(counts[label])}/>)}
    </div>
    <div className="grid gap-4 lg:grid-cols-2">
      <Chart title="Tỷ trọng cảm xúc" dark={dark} option={{
        tooltip: { trigger: "item", formatter: "{b}: {c} ({d}%)" }, legend: { bottom: 0 },
        series: [{ type: "pie", radius: ["48%", "73%"], center: ["50%", "44%"], label: { show: false }, data: labels.map(label => ({ name: names[label], value: counts[label], itemStyle: { color: colors[label] } })) }],
      }}/>
      <Chart title="Cảm xúc theo video" dark={dark} option={{
        tooltip: { trigger: "axis", renderMode: "richText" }, legend: { bottom: 0 }, grid: { bottom: 65 },
        xAxis: { type: "category", data: videoEntries.map(([id]) => titles.get(id) || id), axisLabel: { width: 95, overflow: "truncate" } },
        yAxis: { type: "value" }, series: labels.map(label => ({
          type: "bar", name: names[label], stack: "count", itemStyle: { color: colors[label] },
          data: videoEntries.map(([, value]) => value[label]),
        })),
      }}/>
      {dated.length > 0 && <Chart title="Xu hướng theo ngày đăng bình luận" dark={dark} option={{
        tooltip: { trigger: "axis" }, legend: { bottom: 0 }, grid: { bottom: 65 },
        xAxis: { type: "time" }, yAxis: { type: "value" },
        series: labels.map(label => ({
          type: "line", name: names[label], itemStyle: { color: colors[label] }, showSymbol: dated.length < 15,
          data: dated.map(([day, values]) => [day, values[label]]),
        })),
      }}/>}
      <YouTubeResultCharts rows={rows} dark={dark}/>
    </div>
  </>;
}

function LiveWordCloud({ rows }: { rows: Comment[] }) {
  const [label, setLabel] = useState<Label | "">("");
  const [image, setImage] = useState("");
  const [message, setMessage] = useState("");
  const terms = useMemo(() => rows.filter(row => !label || row.label === label).map(row => row.analysis_text).filter(Boolean), [rows, label]);
  useEffect(() => {
    const abort = new AbortController();
    let url: string | undefined;
    const timer = window.setTimeout(async () => {
      setImage("");
      if (!terms.length) { setMessage("Chưa có bình luận cho nhóm cảm xúc này."); return; }
      setMessage("Đang tạo Word Cloud…");
      try {
        const response = await request("youtube/word-cloud", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ comments: terms, prepared: true }), signal: abort.signal,
        });
        const blob = await response.blob();
        if (!abort.signal.aborted) { url = URL.createObjectURL(blob); setImage(url); setMessage(""); }
      } catch (error) {
        if (!abort.signal.aborted) setMessage(error instanceof Error ? error.message : "Không tạo được Word Cloud.");
      }
    }, 300);
    return () => { window.clearTimeout(timer); abort.abort(); if (url) URL.revokeObjectURL(url); };
  }, [terms]);
  return <section className="panel grid gap-4 p-5">
    <label className="flex flex-wrap items-center gap-3">Cảm xúc
      <select className="field" value={label} onChange={event => setLabel(event.target.value as Label | "")}>
        <option value="">Tất cả</option>{labels.map(item => <option key={item} value={item}>{names[item]}</option>)}
      </select>
    </label>
    {message && <p className="muted" role="status">{message}</p>}
    {image && <figure>
      <img src={image} alt="Word Cloud của bình luận vừa phân tích" width={1000} height={480} className="mx-auto h-auto w-full max-w-3xl"/>
      <figcaption className="muted mt-3 text-center text-sm">Word Cloud sau khi tách từ bằng PyVi và lọc từ dừng tiếng Việt. Dấu gạch dưới nối các tiếng trong cùng một token.</figcaption>
    </figure>}
  </section>;
}

function Comments({ rows }: { rows: Comment[] }) {
  const [search, setSearch] = useState("");
  const [label, setLabel] = useState("");
  const [video, setVideo] = useState("");
  const [minimum, setMinimum] = useState(0);
  const [page, setPage] = useState(1);
  const videos = new Map(rows.map(row => [row.video_id, row.video_title]));
  const filtered = rows.filter(row => (!label || row.label === label) && (!video || row.video_id === video) && row.confidence >= minimum / 100 && row.text.toLocaleLowerCase("vi").includes(search.trim().toLocaleLowerCase("vi")));
  function download() {
    const cell = (value: string | number | null) => {
      const text = String(value ?? "");
      return '"' + (/^[\s]*[=+@-]|^[\t\r\n]/.test(text) ? "'" + text : text).replaceAll('"', '""') + '"';
    };
    const lines = ["comment_id,video_id,video_title,comment,published_at,sentiment,confidence,analysis_text_pyvi"];
    for (const row of filtered) lines.push([row.id, row.video_id, row.video_title, row.text, row.published_at, row.label, row.confidence, row.analysis_text].map(cell).join(","));
    const url = URL.createObjectURL(new Blob(["\ufeff", lines.join("\r\n")], { type: "text/csv;charset=utf-8" }));
    const link = document.createElement("a");
    link.href = url; link.download = "youtube-sentiment.csv"; link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  return <section className="panel grid gap-4 p-5">
    <div className="flex flex-wrap items-center gap-3">
      <input className="field" aria-label="Tìm bình luận" placeholder="Tìm bình luận" value={search} onChange={event => { setSearch(event.target.value); setPage(1); }}/>
      <select className="field" aria-label="Lọc cảm xúc" value={label} onChange={event => { setLabel(event.target.value); setPage(1); }}>
        <option value="">Mọi cảm xúc</option>{labels.map(item => <option key={item} value={item}>{names[item]}</option>)}
      </select>
      <select className="field max-w-full sm:max-w-64" aria-label="Lọc video" value={video} onChange={event => { setVideo(event.target.value); setPage(1); }}>
        <option value="">Mọi video</option>{[...videos].map(([id, title]) => <option key={id} value={id}>{title}</option>)}
      </select>
      <label className="flex items-center gap-2">Tin cậy tối thiểu (%)
        <input className="field w-20" type="number" min={0} max={100} value={minimum} onChange={event => { setMinimum(Math.max(0, Math.min(100, Number(event.target.value)))); setPage(1); }}/>
      </label>
      <button className="control" disabled={!filtered.length} onClick={download}><Download size={16}/>Tải CSV</button>
    </div>
    <p className="muted">{formatNumber(filtered.length)} bình luận</p>
    {filtered.length > 0 && <>
      <div className="overflow-auto"><table className="w-full min-w-[38rem] text-left text-sm">
        <thead><tr>{["Bình luận", "Video", "Cảm xúc", "Tin cậy"].map(text => <th scope="col" className="px-3 py-2" key={text}>{text}</th>)}</tr></thead>
        <tbody>{filtered.slice((page - 1) * 20, page * 20).map(row => <tr key={`${row.video_id}/${row.id}`} className="border-t border-[var(--border)] align-top">
          <td className="px-3 py-3"><details><summary className="cursor-pointer"><span className="inline-block max-w-md align-top"><span className="line-clamp-2 wrap-anywhere">{row.text}</span></span></summary><p className="mt-2 max-h-64 overflow-auto whitespace-pre-wrap wrap-anywhere">{row.text}</p><p className="muted mt-2 max-w-md wrap-anywhere"><strong>Token PyVi sau lọc</strong><br/>{row.analysis_text || "Không còn token sau lọc."}</p></details></td>
          <td className="max-w-48 px-3 py-3">{row.video_title}</td>
          <td className="whitespace-nowrap px-3 py-3">{names[row.label]}</td><td className="px-3 py-3">{formatPercent(row.confidence)}</td>
        </tr>)}</tbody>
      </table></div>
      <div className="flex items-center gap-3"><button className="control" disabled={page <= 1} onClick={() => setPage(page - 1)}>Trang trước</button><span>{page} / {Math.ceil(filtered.length / 20)}</span><button className="control" disabled={page * 20 >= filtered.length} onClick={() => setPage(page + 1)}>Trang sau</button></div>
    </>}
  </section>;
}
