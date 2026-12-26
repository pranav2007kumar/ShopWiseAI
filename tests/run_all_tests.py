"""Run research unit tests and original aspect/verdict function checks."""
from pathlib import Path
import importlib
import sys
import unittest

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tests')]

if __name__ == '__main__':
    suite = unittest.defaultTestLoader.discover(str(ROOT/'tests'), pattern='test_*.py')
    for name in ['test_aspects', 'test_verdict']:
        module = importlib.import_module(name)
        for symbol in sorted(vars(module)):
            value = getattr(module, symbol)
            if symbol.startswith('test_') and callable(value):
                suite.addTest(unittest.FunctionTestCase(value))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
