export type ChallengeState = {
  tests: string[];
  submission: string | null;
};

export type ChallengeAction =
  | { type: 'test'; key: string }
  | { type: 'submit'; key: string }
  | { type: 'reset' };

export const initialChallenge = (): ChallengeState => ({ tests: [], submission: null });

export function challengeReducer(state: ChallengeState, action: ChallengeAction): ChallengeState {
  if (action.type === 'reset') return initialChallenge();
  if (state.submission !== null) return state;
  if (action.type === 'submit') return { ...state, submission: action.key };
  if (state.tests.length >= 8) return state;
  return { ...state, tests: [...state.tests, action.key] };
}

export function hasTested(state: ChallengeState, key: string): boolean {
  return state.tests.includes(key);
}
