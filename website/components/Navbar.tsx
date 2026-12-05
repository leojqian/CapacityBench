export default function Navbar() {
  return (
<header className="nav wrap">
<a className="brand" href="#">
<span className="logo" aria-hidden="true">▥</span> CapacityBench<span className="beta">EVAL / 01</span>
</a>
<nav aria-label="Main navigation">
<a href="#challenge">Playground</a>
<a href="#results">Results</a>
<a href="#method">Method</a>
<a className="repo" href="https://github.com/leojqian/CapacityBench">GitHub</a>
</nav>
</header>
  );
}
