export const money = (n: number) => `$${n.toFixed(4)}`;
export const latency = (n: number | null) => n === null ? '∞' : n.toFixed(1);
export const percent = (n: number) => `${(n * 100).toFixed(1)}%`;
