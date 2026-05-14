"""
Fix the train_fn call in runner.py to pass n_stack.
The call uses positional args, not kwargs, which is why the regex missed.
"""
from pathlib import Path
import ast

path = Path(r"C:\Aurum_Neural_Edge\aria\experiments\runner.py")
content = path.read_text(encoding="utf-8")

old = '''self.train_fn(train_features, train_labels, reward_fn,
                             seed, self.config.train_timesteps)'''
new = '''self.train_fn(train_features, train_labels, reward_fn,
                             seed, self.config.train_timesteps,
                             n_stack=self.config.n_stack)'''

if old in content:
    content = content.replace(old, new)
    path.write_text(content, encoding="utf-8")
    print("Patched: train_fn call now passes n_stack")
else:
    print("ERROR: pattern not found")

try:
    ast.parse(path.read_text(encoding="utf-8"))
    print("runner.py parses cleanly")
except SyntaxError as e:
    print(f"SYNTAX ERROR line {e.lineno}: {e.msg}")