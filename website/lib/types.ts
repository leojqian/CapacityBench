export type Scenario = 'burst' | 'steady' | 'diurnal';
export type Profile = 'embed-small' | 'rerank-large';
export type PolicyName = 'lean' | 'buffered' | 'patient';
export type Mode = 'oneshot' | 'loadtest';
export type TargetsMet = { p95: boolean; served: boolean; idle: boolean };

export interface Metrics {
  p95_ms: number | null;
  served_frac: number;
  idle_usd: number;
  cost_usd: number;
  targets_met: TargetsMet;
}

export interface Grade {
  passed: boolean;
  passes: number;
  score: number;
  efficiency: number;
  mean_cost_usd: number;
  violations: Record<keyof TargetsMet, number>;
}

export interface Configuration {
  gpu: string;
  max_batch_size: number;
  min_containers: number;
  wait_ms: number;
  buffer_containers: number;
  max_containers: number;
  scaledown_window_s: number;
}

export interface Experiment {
  config: Configuration;
  dev: Metrics;
  heldout: Metrics[];
  grade: Grade;
}

export interface Task {
  id: string;
  scenario: Scenario;
  profile: Profile;
  traffic: {
    kind: Scenario;
    base_rps: number;
    peak_rps: number;
    horizon_s: number;
    bursts: [number, number][];
  };
  targets: { p95_ms: number; served_frac: number; idle_budget_usd: number };
  gpus: Record<string, { price_per_s: number; cold_start_ms: number }>;
  records: Record<string, Experiment>;
  reference_cost: number;
}

export interface ModelResult {
  model: string;
  mode: string;
  mean_score: number;
  score_ci_lo: number;
  score_ci_hi: number;
  pass_rate: number;
}

export interface DemoData {
  tasks: Task[];
  policies: Record<PolicyName, Pick<Configuration, 'wait_ms' | 'buffer_containers' | 'max_containers' | 'scaledown_window_s'>>;
  results: ModelResult[];
}
