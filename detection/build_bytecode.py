"""Build sourceless Python application modules for the runtime image."""

import ast
import marshal
from pathlib import Path
import py_compile
import sys
from types import CodeType


class ObfuscateSource(ast.NodeTransformer):
    def visit_Constant(self, node):
        if isinstance(node.value, str) and len(node.value) > 1:
            expression = ast.Subscript(
                value=ast.Constant(node.value[::-1]),
                slice=ast.Slice(step=ast.Constant(-1)),
                ctx=ast.Load(),
            )
            return ast.copy_location(expression, node)
        return node

    def visit_JoinedStr(self, node):
        node.values = [
            self.visit(value) if isinstance(value, ast.FormattedValue) else value
            for value in node.values
        ]
        return node

    def visit_Match(self, node):
        node.subject = self.visit(node.subject)
        for case in node.cases:
            if case.guard is not None:
                case.guard = self.visit(case.guard)
            case.body = [self.visit(statement) for statement in case.body]
        return node

    def visit_scope(self, node):
        # Keep docstrings intact because the CLI uses its module docstring.
        if ast.get_docstring(node, clean=False) is None:
            return self.generic_visit(node)
        docstring = node.body.pop(0)
        self.generic_visit(node)
        node.body.insert(0, docstring)
        return node

    visit_Module = visit_scope
    visit_FunctionDef = visit_scope
    visit_AsyncFunctionDef = visit_scope
    visit_ClassDef = visit_scope


def obfuscate_code(code, module_id):
    arg_count = code.co_argcount + code.co_kwonlyargcount
    arg_count += bool(code.co_flags & 0x04) + bool(code.co_flags & 0x08)
    variables = tuple(
        name if index < arg_count or name in code.co_cellvars else f"_local_{index}"
        for index, name in enumerate(code.co_varnames)
    )
    constants = tuple(
        obfuscate_code(item, module_id) if isinstance(item, CodeType) else item
        for item in code.co_consts
    )
    return code.replace(co_filename=f"<phase-detection:{module_id}>",
                        co_varnames=variables, co_consts=constants)


def build(source_root, output_root):
    for module_id, source in enumerate(sorted(source_root.rglob("*.py")), 1):
        relative = source.relative_to(source_root)
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(relative))
        tree = ast.fix_missing_locations(ObfuscateSource().visit(tree))
        source.write_text(ast.unparse(tree) + "\n", encoding="utf-8")
        target = (output_root / relative).with_suffix(".pyc")
        target.parent.mkdir(parents=True, exist_ok=True)
        py_compile.compile(str(source), cfile=str(target), doraise=True,
                           invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)
        compiled = target.read_bytes()
        code = marshal.loads(compiled[16:])
        target.write_bytes(compiled[:16] + marshal.dumps(obfuscate_code(code, module_id)))


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
