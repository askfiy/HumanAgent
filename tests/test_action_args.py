import ast
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock


class ActionArgs(unittest.IsolatedAsyncioTestCase):
    async def test_dispatch(self):
        # Isolate the nested factory without starting messaging services.
        src = Path(__file__).resolve().parents[1] / 'core/engine.py'
        tree = ast.parse(src.read_text(encoding="utf-8"))
        factory, = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == '_make_handler']
        ns = dict(json=json, ActionProtocol=object, Any=object, env=object(), collected_attachments=[], flags={})
        exec(compile(ast.Module(body=[factory], type_ignores=[]), str(src), 'exec'), ns)
        run = AsyncMock(return_value=SimpleNamespace(text='ok', attachments=[], side_effects={}))
        action = SimpleNamespace(input_schema={'required':['text']}, run=run)
        invoke = ns['_make_handler'](action)
        for raw in ('{', 'null', '[]', '1', '"foo"', '{}', ''):
            with self.subTest(raw=raw):
                self.assertIn('未执行', await invoke(None, raw))
                run.assert_not_called()
        self.assertEqual(await invoke(None, '{"text":"hi"}'), 'ok')
        run.assert_awaited_once_with({'text':'hi'}, ns['env'])

        run.reset_mock()
        action.input_schema = {}
        for raw in ('{', 'null', '[]'):
            with self.subTest(no_required=raw):
                self.assertIn('未执行', await invoke(None, raw))
                run.assert_not_called()
        self.assertEqual(await invoke(None, ''), 'ok')
        run.assert_awaited_once_with({}, ns['env'])
