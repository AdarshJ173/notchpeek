# Rules for every sub-agent (set by the user + orchestrator)
1. Read PROMPT.md (spec) and docs/HOST.md first. Zero stubs/todo!/unimplemented!/fake mocks in production paths.
2. COMMIT AND PUSH after every small step (user's standing order): `git add -A && git commit -m "<msg>" -m "Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>" && git fetch origin && git rebase origin/main && git push origin HEAD:main`. On Cargo.lock conflicts: take theirs, run `cargo check`, re-add. Never leave work uncommitted. No secrets, no model binaries, no mp4.
3. Touch ONLY the files of your own crate(s)/assets listed in your task, to avoid merge conflicts. If you need a change elsewhere (e.g. a shared type in core-state), keep it minimal, additive, and commit it separately and first.
4. Use your own CARGO_TARGET_DIR (e.g. /tmp/target-<yourname>) so parallel builds do not lock each other.
5. Before reporting: `cargo check`, `cargo clippy --all-targets`, `cargo test` for your crate(s) must be clean with zero warnings. Report honestly: what is real, what is untested, test counts, commit SHA pushed.
6. Hardware here: AMD Radeon 880M via Vulkan (wgpu), NVIDIA unusable, no CUDA. Real webcam at /dev/video0, GNOME Wayland.
