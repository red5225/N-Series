#!/usr/bin/env python3
"""Dependency-free byte tokenizer and next-token dataset utilities."""
from pathlib import Path
from typing import Iterator, List, Tuple
import argparse

class ByteTokenizer:
    vocab_size = 256
    def encode(self, text: str) -> List[int]:
        return list(text.encode("utf-8"))
    def decode(self, token_ids: List[int]) -> str:
        return bytes(token_ids).decode("utf-8", errors="replace")

def next_token_windows(token_ids: List[int], context_length: int) -> Iterator[Tuple[List[int], List[int]]]:
    if context_length < 1:
        raise ValueError("context_length must be positive")
    for start in range(max(0, len(token_ids) - context_length)):
        yield (token_ids[start:start+context_length],
               token_ids[start+1:start+context_length+1])

def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    enc=sub.add_parser("encode")
    enc.add_argument("input",type=Path); enc.add_argument("output",type=Path)
    ins=sub.add_parser("inspect"); ins.add_argument("input",type=Path)
    args=parser.parse_args()
    if args.command=="inspect":
        raw=args.input.read_bytes()
        try: raw.decode("utf-8"); valid=True
        except UnicodeDecodeError: valid=False
        print(f"path: {args.input}\nbytes: {len(raw)}\nbyte vocabulary: 256\nvalid UTF-8: {valid}")
        return 0
    ids=ByteTokenizer().encode(args.input.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text("".join(f"{x}\n" for x in ids),encoding="ascii")
    print(f"wrote {len(ids)} token IDs to {args.output}")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
