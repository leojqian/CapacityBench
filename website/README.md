# CapacityBench website

The same core stack as Vantgrove: **Next.js 16 App Router, React 19, TypeScript 5, Tailwind CSS 4, and npm**. Next.js is pinned to the patched 16.5.0 release rather than Vantgrove's older 16.2.7. React stays at 19.2.4. The lockfile records exact dependencies.

## Run locally

```sh
cd website
npm ci
npm run dev
```

Open http://localhost:3000. Build, check and preview the exported website:

```sh
npm test
npm run typecheck
npm run build
npm start
```

`npm start` serves the static `out/` directory at http://localhost:4173 using Python's built-in HTTP server. Next.js `output: 'export'` makes the production site deployable on static hosting; `next start` does not support that output mode. Python 3 is already required by CapacityBench.

## Structure

- `app/`: App Router page, layout, metadata, icon and global styles.
- `components/`: React playground, scorecard, expected-rate chart, leaderboard and story sections.
- `lib/`: TypeScript dataset types, formatting, and immutable challenge reducer.
- `public/demo-data.json`: verified precomputed simulator results, fetched once by the React client.
- `tests/`: reducer and React rendering tests, plus Python exporter checks.
- `export_demo.py`: offline dataset generator using the frozen benchmark.

Tailwind utilities cover new layout and presentation elements. The existing design's shared component styles remain in `app/globals.css`, with theme colors exposed through Tailwind's `@theme` block, following Vantgrove's structure. Google Fonts have system-font fallbacks.

## Refresh demo data

From the repository root with its Python environment activated:

```sh
python -m website.export_demo
python -m pytest website/tests/test_export.py
```

The exporter computes six pilot tasks × 144 configurations. Each contains one development result, five held-out results, and the actual grade from `capacitybench.grade.grade`. Non-finite latency becomes JSON null and displays as infinity. Stored trace hashes are verified; never regenerate hashes to bypass a mismatch.

GPU, batch size and minimum containers are independent controls. Wait, buffer, maximum containers and scale-down are grouped into three visible presets. Every configuration is on the frozen grid. The full-grid oracle's held-out reference cost is unchanged. The downloadable results make this a learning demonstration, not a secure evaluation. No seeds, raw traces or oracle configuration are exported.

The four-model table comes directly from `results/summary.csv`. Post-freeze models and probe results are excluded. The page includes the updated post-hoc sensitivity caveat: under slower service models with shifted targets, Opus's lead over Haiku was no longer detectable; this is inconclusive, not a reversal.

The existing private Sites deployment uses the static Next.js export. Its isolated source repository contains the frontend, not benchmark logs or credentials. The main repository's frozen files remain untouched.
