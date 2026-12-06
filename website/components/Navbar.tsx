export default function Navbar() {
  return (
<header className="nav wrap">
<a className="brand" href="#">
<img src="/icon.svg" width={30} height={30} className="shrink-0" alt="" /> CapacityBench<span className="beta">EVAL / 01</span>
</a>
<nav aria-label="Main navigation">
<a href="#challenge">Simulator</a>
<a href="#results">Results</a>
<a href="#method">Method</a>
<a className="repo" href="https://github.com/leojqian/CapacityBench">GitHub</a>
</nav>
</header>
  );
}
