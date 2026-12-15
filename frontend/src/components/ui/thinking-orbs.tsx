"use client";

import { useEffect, useRef } from "react";

/** One state per thing an agent does; `default` is always the first look. */
export const VARIANTS = {
  base: ["default"],
  working: ["default", "gyro"],
  reasoning: ["default", "twins"],
  searching: ["default", "lighthouse"],
  background: ["default", "spiral"],
  retrying: ["default", "surge"],
  compacting: ["default", "squeeze", "fuse"],
  waiting: ["default"],
} as const;

export type OrbState = keyof typeof VARIANTS;
export type OrbVariant<S extends OrbState = OrbState> = (typeof VARIANTS)[S][number];
export type OrbLook = { state?: undefined; variant?: undefined } | {
  [S in OrbState]: { state: S; variant?: OrbVariant<S> }
}[OrbState];
type Look = OrbState | `${Exclude<OrbState, "working" | "reasoning" | "searching" | "background" | "retrying" | "compacting">}-${string}` | `${"working" | "reasoning" | "searching" | "background" | "retrying" | "compacting"}-${string}`;

const TAU = Math.PI * 2;
const GOLDEN = Math.PI * (3 - Math.sqrt(5));
const ease = (x: number) => (1 - Math.cos(Math.PI * x)) / 2;
const hash = (n: number) => { const s = Math.sin(n * 127.1) * 43758.5453; return s - Math.floor(s); };
const dist2 = (a: number[], b: number[]) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2;

/** Nearest neighbours, closest first. */
export function nearest(pts: number[][], i: number, k: number) {
  const found: { i: number; d: number }[] = [];
  for (let j = 0; j < pts.length; j++) {
    if (j === i) continue;
    const d = dist2(pts[i], pts[j]);
    let at = found.findIndex((v) => d < v.d);
    if (at < 0) at = found.length;
    if (at < k) found.splice(at, 0, { i: j, d });
    if (found.length > k) found.pop();
  }
  return found.map((v) => v.i);
}

export type OrbShape = { points: (count: number, look: string) => number[][]; scale?: number; tip?: number };
export type OrbRender = {
  mount: (orb: { make: (tag: string) => SVGElement; pts: number[][]; size: number; radius: number }) => {
    dot: (i: number, x: number, y: number, r: number, a: number, dx: number, dy: number) => void;
    frame?: () => void;
  };
  flat?: boolean;
};
export type OrbOptions = OrbLook & {
  size?: number; speed?: number; label?: string; shape?: OrbShape | OrbShape["points"];
  render?: OrbRender; density?: number; dotSize?: number; tilt?: number;
};

const DOTS: OrbRender = {
  mount: ({ make, pts }) => {
    const circles = pts.map(() => make("circle"));
    return { dot(i, x, y, r, a) {
      const circle = circles[i];
      circle.setAttribute("cx", x.toFixed(2)); circle.setAttribute("cy", y.toFixed(2));
      circle.setAttribute("r", Math.max(.45, r).toFixed(2)); circle.setAttribute("fill-opacity", Math.max(0, Math.min(1, a)).toFixed(2));
    } };
  },
};

const clocks = new Map<string, { t: number; last: number }>();
function tick(key: string, now: number, speed: number) {
  let c = clocks.get(key);
  if (!c) clocks.set(key, c = { t: 0, last: now });
  if (now > c.last) { c.t += Math.min(now - c.last, 100) * speed; c.last = now; }
  return c.t;
}

function makePoints(count: number, look: string, shape?: OrbShape): number[][] {
  if (shape) return shape.points(count, look);
  if (look === "background-spiral") {
    const arms = 8, out: number[][] = [];
    for (let a = 0; a < arms; a++) for (let j = 0; j < Math.ceil(count / arms); j++) {
      const lat = -1.35 + (2.7 * j) / Math.ceil(count / arms), lon = (a * TAU) / arms + lat;
      out.push([Math.cos(lat) * Math.cos(lon), Math.sin(lat), Math.cos(lat) * Math.sin(lon)]);
    }
    return out.slice(0, count);
  }
  return Array.from({ length: count }, (_, i) => {
    const y = 1 - (2 * (i + .5)) / count, r = Math.sqrt(1 - y * y), t = i * GOLDEN;
    return [r * Math.cos(t), y, r * Math.sin(t)];
  });
}

/** Draw one animated dotted orb into an SVG element. */
export function mountOrb(svg: SVGSVGElement, options: OrbOptions = {}) {
  const { state: requested, variant = "default", size = 20, speed = 1, label, shape, render = DOTS, density = 1, dotSize = 1, tilt = 20 } = options;
  const state: OrbState = requested && requested in VARIANTS ? requested : "base";
  const allowed = VARIANTS[state] as readonly string[];
  const look = `${state}${variant !== "default" && allowed.includes(variant) ? `-${variant}` : ""}` as Look;
  svg.setAttribute("viewBox", `0 0 ${size} ${size}`); svg.setAttribute("width", `${size}`); svg.setAttribute("height", `${size}`);
  if (label) { svg.setAttribute("role", "img"); svg.setAttribute("aria-label", label); svg.removeAttribute("aria-hidden"); }
  else { svg.setAttribute("aria-hidden", "true"); svg.removeAttribute("role"); svg.removeAttribute("aria-label"); }
  const form = typeof shape === "function" ? { points: shape } : shape;
  const count = Math.max(8, Math.round(size * (state === "background" ? 1 : 4) * density));
  const pts = makePoints(count, look, form), c = size / 2, radius = (size / 64) ** .6 * .72 * Math.sqrt(state === "background" ? 4 : 1) * dotSize;
  const R = c * .8 * (form?.scale ?? 1);
  const make = (tag: string) => svg.appendChild(document.createElementNS("http://www.w3.org/2000/svg", tag));
  const drawer = render.mount({ make: make as (tag: string) => SVGElement, pts, size, radius });
  const neighbors = state === "reasoning" || look === "reasoning-twins" ? pts.map((_, i) => nearest(pts, i, 24)) : [];
  const walks: number[][] = [[], ...(look === "reasoning-twins" ? [[]] : [])];
  let hop = 0;
  const draw = (t: number) => {
    const period = state === "working" ? 3000 : state === "reasoning" ? 6500 : state === "searching" || state === "background" || state === "retrying" || state === "waiting" ? 13000 : state === "compacting" ? 10000 : 6500;
    const yaw = look === "retrying-surge" ? Math.floor(t / 3250) * TAU + ease((t % 3250) / 3250) * TAU : t / period * TAU;
    const pitch = ((render.flat ? 0 : tilt) + (form?.tip ?? 0) + (look === "working-gyro" ? 10 * Math.cos(t / 800) : 0)) * Math.PI / 180;
    const sy = Math.sin(yaw), cy = Math.cos(yaw), st = Math.sin(pitch), ct = Math.cos(pitch);
    const facing = (k: number) => pts[k][1] * st + (-pts[k][0] * sy + pts[k][2] * cy) * ct;
    const lit = new Map<number, number>();
    if (neighbors.length) {
      const n = Math.floor(t / 220), f = (t % 220) / 220;
      if (!walks[0].length) walks.forEach((w) => w.push(pts.reduce((best, _, i) => facing(i) > facing(best) ? i : best, 0)));
      while (hop < n) { walks.forEach((w, wi) => { const from = w[w.length - 1]; const next = neighbors[from].filter((v) => !w.slice(-7).includes(v)).sort((a,b) => facing(b) + hash(hop * 37 + b + wi * 711) * .25 - facing(a))[0] ?? neighbors[from][0]; w.push(next); if (w.length > 16) w.shift(); }); hop++; }
      walks.forEach((w) => { for (let j = 0; j < 5; j++) { const i = w[w.length - 1 - j]; if (i !== undefined) lit.set(i, Math.max(lit.get(i) ?? 0, j ? 1 - (j - 1 + f) / 5 : ease(Math.min(1, f * 2)))); } });
    }
    const lensTheta = (t / 1800) * 2.45, lens = [Math.sin(.55) * Math.cos(lensTheta), Math.sin(.55) * Math.sin(lensTheta), Math.cos(.55)];
    const sweepU = (t % 2800) / 2800, sweepAt = -1.15 + 2.3 * Math.min(1, sweepU / .7);
    pts.forEach(([x,y,z], i) => {
      let vx = x * cy + z * sy, vz0 = -x * sy + z * cy;
      let vy = y * ct - vz0 * st; const vz = y * st + vz0 * ct, depth = (vz + 1) / 2;
      let r = (size / 64) ** .6 * .72 * dotSize * (.5 + 1.4 * depth), a = Math.max(0, (depth - .3) / .7);
      if (state === "working") { const ring = Math.exp(-(((vy - (1.3 - 2.6 * ease((t % 1700) / 1200))) / .2) ** 2)); r *= 1 + .6 * ring; a += (1 - a) * ring; }
      if (state === "searching") { const d = Math.acos(Math.min(1, vx * lens[0] + vy * lens[1] + vz * lens[2])); const glow = d < .6 ? (1 - (d / .6) ** 2) ** 2 : 0; a *= .45 + .55 * glow; r *= 1 + .6 * glow; }
      if (state === "searching" && variant === "lighthouse") { const beam = Math.max(0, Math.cos(Math.atan2(vy, vx) - t / 1800)); a *= .35 + .65 * beam; }
      if (state === "background") a *= .7;
      if (state === "reasoning") { const spark = lit.get(i) ?? 0; a *= .45 + .55 * spark; r *= 1 + .55 * spark; }
      if (state === "waiting") { const comet = Math.exp(-((((Math.atan2(vy, vx) - t / 600) % TAU) / .4) ** 2)); a *= .5 + .5 * comet; r *= 1 + comet; }
      if (state === "compacting") { const packed = Math.max(0, Math.min(1, (sweepAt - vx) / .2)) * (sweepU < .7 ? 1 : 1 - ease(Math.min(1,(sweepU-.7)/.3))); vx *= 1 - .2 * packed; vy *= 1 - .2 * packed; r *= 1 - .3 * packed; }
      drawer.dot(i, c + vx * R, c - vy * R, r, a, vz0, -x * st);
    });
    drawer.frame?.();
  };
  const key = `${look}@${speed}`; draw(tick(key, performance.now(), speed));
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let raf = 0, visible = true, dead = false;
  const io = new IntersectionObserver((entries) => { visible = entries.at(-1)?.isIntersecting ?? true; }); io.observe(svg);
  const frame = (now: number) => { if (dead) return; const t = tick(key, now, speed); if (visible) draw(t); raf = requestAnimationFrame(frame); };
  const pause = () => { cancelAnimationFrame(raf); raf = 0; };
  const play = () => { if (!raf && !reduced && !dead) raf = requestAnimationFrame(frame); };
  play();
  return { pause, play, destroy() { dead = true; pause(); io.disconnect(); svg.replaceChildren(); } };
}

/** Animated dotted sphere for agent activity. Its dots inherit the current text color. */
export function Orb({ state, variant, size = 20, speed = 1, paused = false, label, shape, render, density, dotSize, tilt, className }: OrbOptions & { paused?: boolean; className?: string }) {
  const ref = useRef<SVGSVGElement>(null), orb = useRef<ReturnType<typeof mountOrb> | null>(null);
  useEffect(() => {
    const mounted = mountOrb(ref.current!, { state, variant, size, speed, label, shape, render, density, dotSize, tilt } as OrbOptions);
    orb.current = mounted; return mounted.destroy;
  }, [state, variant, size, speed, label, shape, render, density, dotSize, tilt]);
  useEffect(() => { if (paused) orb.current?.pause(); else orb.current?.play(); }, [paused, state, variant, size, speed, label, shape, render, density, dotSize, tilt]);
  const a11y = label ? { role: "img", "aria-label": label } : { "aria-hidden": true as const };
  return <svg ref={ref} width={size} height={size} viewBox={`0 0 ${size} ${size}`} fill="currentColor" className={className} {...a11y} />;
}
