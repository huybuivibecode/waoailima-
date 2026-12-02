"use client";

import { useEffect, useRef } from "react";
import * as echarts from "echarts";
import type { EChartsOption } from "echarts";

export function Chart({ title, option, dark }: { title: string; option: EChartsOption; dark: boolean }) {
  const target = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!target.current) return;
    const chart = echarts.init(target.current, dark ? "dark" : undefined);
    chart.setOption({ ...option, backgroundColor: "transparent" });
    const observer = new ResizeObserver(() => chart.resize());
    observer.observe(target.current);
    return () => { observer.disconnect(); chart.dispose(); };
  }, [option, dark]);
  return <section className="panel min-w-0 p-5"><h2 className="font-semibold">{title}</h2><div aria-label={title} role="img" className="h-72" ref={target} /></section>;
}
