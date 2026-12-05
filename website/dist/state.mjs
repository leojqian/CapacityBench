export class Challenge {
  constructor() { this.reset(); }
  reset() { this.history = []; this.submission = null; }
  get remaining() { return 8 - this.history.length; }
  test(key, result) {
    if (!this.remaining || this.submission) return false;
    this.history.push({key, result}); return true;
  }
  latest(key) { return this.history.findLast(x => x.key === key)?.result ?? null; }
  submit(key, result) {
    if (this.submission) return false;
    this.submission = {key, result}; return true;
  }
}
