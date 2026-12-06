'use client';

import { useEffect, useState } from 'react';
import type { DemoData } from '@/lib/types';
import Playground from './Playground';
import Leaderboard from './Leaderboard';

export default function Demo() {
  const [data, setData] = useState<DemoData | null>(null);
  const [error, setError] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      try {
        const response = await fetch('/demo-data.json', { signal: controller.signal });
        if (!response.ok) throw new Error('Dataset unavailable');
        const dataset: DemoData = await response.json();
        if (!dataset.tasks?.length || !dataset.policies || !dataset.results) throw new Error('Invalid dataset');
        setData(dataset);
      } catch {
        if (!controller.signal.aborted) setError(true);
      }
    }
    void load();
    return () => controller.abort();
  }, []);

  if (!data) return (
    <section id="challenge" className="play-section">
      <div className="wrap" role="status">
        {error ? 'The experiment data could not load. Please refresh the page to retry.' : 'Loading the experiment…'}
        <noscript>Enable JavaScript to change deployment settings and view model results.</noscript>
      </div>
    </section>
  );

  return <><Playground data={data} /><Leaderboard results={data.results} /></>;
}
