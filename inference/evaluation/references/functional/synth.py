"""synth.py - deterministic synthetic prompt text (no external files): a Python-like codebase of N tokens.

Functions follow a few templates with varied names and literals, so the text is realistic for a code model (a drafter
predicts part of it) and identical for a given (seed, size) on every machine.
    python3 -I synth.py TOKENS [SEED] > text.txt
    from synth import corpus; corpus(tokens, seed)"""
import random, sys

CHARS_PER_TOKEN = 4.22      # measured on Muse Glimmer's tokenizer for this generator: 663,600 chars -> ~157K tokens
WORDS = ("cache entry request buffer session token stream window prefix state chunk layer kernel device budget slot "
         "queue record batch index range limit offset value config handler client server packet frame route").split()
TEMPLATES = [
    "def {f}({a}, {b}=None):\n    \"\"\"Return the {w1} of {a} limited by {b}.\"\"\"\n    if {b} is None:\n        {b} = {n}\n"
    "    result = []\n    for item in {a}:\n        if len(result) >= {b}:\n            break\n        result.append(item.{w2})\n"
    "    return result\n\n",
    "class {C}:\n    \"\"\"A {w1} {w2} with a bounded {w3}.\"\"\"\n\n    def __init__(self, {a}, {b}={n}):\n        self.{a} = {a}\n"
    "        self.{b} = {b}\n        self._{w3} = {{}}\n\n    def {f}(self, key):\n        if key in self._{w3}:\n"
    "            return self._{w3}[key]\n        value = self.{a}.get(key, {n})\n        self._{w3}[key] = value\n"
    "        return value\n\n",
    "def test_{f}():\n    {a} = {C}({n})\n    assert {a}.{w1}_{w2}() == {n}\n    {a}.{w3}({n2})\n"
    "    assert {a}.{w1}_{w2}() == {n2}, \"{w1} {w2} after {w3}\"\n\n",
]

def corpus(tokens: int, seed: int = 7) -> str:
    rnd = random.Random(seed)
    out, size, target = [], 0, int(tokens * CHARS_PER_TOKEN)
    while size < target:
        w = rnd.sample(WORDS, 6)
        piece = rnd.choice(TEMPLATES).format(
            f=f"{w[0]}_{w[1]}", a=w[2], b=f"max_{w[3]}", C="".join(x.title() for x in w[3:5]), w1=w[0], w2=w[4],
            w3=w[5], n=rnd.randint(2, 4096), n2=rnd.randint(2, 4096))
        if rnd.random() < 0.05:
            piece = f"# ---- module {w[0]}/{w[1]}.py ----\n\n" + piece
        out.append(piece); size += len(piece)
    return "".join(out)[:target]

if __name__ == "__main__":
    sys.stdout.write(corpus(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 7))
