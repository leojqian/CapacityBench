# Vantgrove stack migration

Requested: mainly use the user's familiar Vantgrove stack. Confirmed from its package.json: Next.js 16.2.7, React 19.2.4, TypeScript 5, Tailwind 4, App Router and npm.

Keep the design, six tasks, 864 exact precomputed configurations, and updated latency-sensitivity disclosure. Keep the frozen Python benchmark unchanged. Next.js 16.5.0 (patched after npm audit flagged 16.2.7) static export preserves the existing Sites deployment and private audience.

1. Add matching framework dependencies, TypeScript and Tailwind setup.
2. Port challenge state to an immutable typed reducer with tests for budget exhaustion, stale outputs, submission and restart. Move data to public/.
3. Replace manual DOM rendering with typed React components: playground, traffic chart, scorecard, leaderboard; render static story sections via App Router.
4. Verify tests, TypeScript and production export; independent review; publish to the same Site and push the website branch. Browser QA remains unavailable in this session.

The user separately requested merging the current website into impl/capacitybench. Merged and pushed 35c7b6a to impl/capacitybench after 214 Python tests and both original JavaScript tests passed. The Next.js migration continues on task-8-website.

Verification: six TypeScript/React tests and typecheck pass; Next.js production export builds; dataset unchanged byte-for-byte; npm install audit reports zero vulnerabilities. Independent review found no blocking bugs; fixed its minor Tailwind link-layer observation. Browser host remains unavailable.
