"""Helpers for exercising the Rust-compatible bodies of checked Rattle programs."""


def rust_body(source: str) -> str:
    """Remove the pilot's single-line proof annotations for rustc."""
    return "\n".join(
        line
        for line in source.splitlines()
        if not line.strip().startswith(
            ("#[total]", "requires ", "ensures ", "ghost ", "prove!")
        )
    )
