# Spec 13 code-execution arm: the agent's python() sandbox. A calculator, not the grader: nothing from the
# repository is copied in (no simulator, grader, task file, seed or trace; AGENTS.md rule 2).
FROM python:3.12-bookworm
RUN pip install --no-cache-dir numpy==2.4.6 scipy==1.18.1
# The root filesystem is read-only (compose.yaml); /tmp is a writable tmpfs and the working directory, so a
# relative-path write such as open("out.csv", "w") works.
WORKDIR /tmp
