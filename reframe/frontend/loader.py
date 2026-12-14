# Copyright 2016-2024 Swiss National Supercomputing Centre (CSCS/ETH Zurich)
# ReFrame Project Developers. See the top-level LICENSE file for details.
#
# SPDX-License-Identifier: BSD-3-Clause

#
# Regression test loader
#

import ast
import inspect
import os
import sys
import traceback

import reframe.utility as util
import reframe.utility.osext as osext
from reframe.core.exceptions import NameConflictError, is_severe, what
from reframe.core.logging import getlogger, time_function


class no_op:
    def __enter__(self):
        pass

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass


class RegressionCheckValidator(ast.NodeVisitor):
    '''Check if a source file reads `simple_test` from ReFrame.'''

    def __init__(self):
        # Names bound to `simple_test` and to ReFrame modules, respectively
        self._simple_test_names = set()
        self._module_names = set()
        self._registers_tests = False

    @property
    def valid(self):
        return self._registers_tests

    @staticmethod
    def _is_reframe_module(name):
        return name == 'reframe' or name.startswith('reframe.')

    def visit_Import(self, node):
        for m in node.names:
            if self._is_reframe_module(m.name):
                # `import reframe.x` binds `reframe`
                self._module_names.add(m.asname or m.name.split('.')[0])

    def visit_ImportFrom(self, node):
        # Relative imports (`node.level > 0`) never refer to ReFrame
        if node.level or not self._is_reframe_module(node.module):
            return

        for m in node.names:
            if m.name in ('simple_test', '*'):
                self._simple_test_names.add(m.asname or 'simple_test')
            else:
                # Handle `simple_test` read through an imported submodule,
                # e.g., `from reframe.core import decorators`
                self._module_names.add(m.asname or m.name)

    def visit_Attribute(self, node):
        if node.attr == 'simple_test' and isinstance(node.ctx, ast.Load):
            # Find the root of a dotted name, e.g., `reframe.core.decorators`
            root = node.value
            while isinstance(root, ast.Attribute):
                root = root.value

            if isinstance(root, ast.Name) and root.id in self._module_names:
                self._registers_tests = True

        self.generic_visit(node)

    def visit_Name(self, node):
        if (node.id in self._simple_test_names and
            isinstance(node.ctx, ast.Load)):
            self._registers_tests = True


class RegressionCheckLoader:
    def __init__(self, load_path, recurse=False, external_vars=None,
                 skip_system_check=False, skip_prgenv_check=False):
        # Expand any environment variables and symlinks
        load_path = [os.path.realpath(osext.expandvars(p)) for p in load_path]
        self._load_path = osext.unique_abs_paths(load_path, recurse)
        self._recurse = recurse

        # Loaded tests by name; maps test names to the file that were defined
        self._loaded = {}

        # Variables set in the command line
        self._external_vars = external_vars or {}
        self._unset_vars = {}
        self._skip_system_check = bool(skip_system_check)
        self._skip_prgenv_check = bool(skip_prgenv_check)

    def unset_vars(self, testname):
        return self._unset_vars.get(testname, [])

    def _module_name(self, filename):
        '''Figure out a module name from filename.

        If filename is an absolute path, module name will the basename without
        the extension. Otherwise, it will be the same as path with `/' replaced
        by `.' and without the final file extension.'''
        if os.path.isabs(filename):
            return os.path.splitext(os.path.basename(filename))[0]
        else:
            return (os.path.splitext(filename)[0]).replace('/', '.')

    def _validate_source(self, filename):
        '''Check if `filename` is a valid Reframe source file.'''

        with open(filename, 'r') as f:
            source_tree = ast.parse(f.read(), filename)

        msg = f'Validating {filename!r}: '
        validator = RegressionCheckValidator()
        validator.visit(source_tree)
        if validator.valid:
            msg += 'OK'
        else:
            msg += 'not a test file'

        getlogger().debug(msg)
        return validator.valid

    def _validate_check(self, check):
        import reframe.utility as util

        name = type(check).__name__
        checkfile = os.path.relpath(inspect.getfile(type(check)))
        required_attrs = ['valid_systems', 'valid_prog_environs']
        for attr in required_attrs:
            if not hasattr(check, attr):
                getlogger().warning(
                    f'skipping test {name!r}: {attr!r} not defined'
                )
                return False

        is_copyable = util.attr_validator(lambda obj: util.is_copyable(obj))
        valid, attr = is_copyable(check)
        if not valid:
            getlogger().warning(
                f'{checkfile}: {attr!r} is not copyable; '
                f'not copyable attributes are not '
                f'allowed inside the __init__() method or post-init hooks; '
                f'consider setting them in another pipeline hook instead'
            )
            return False

        return True

    @property
    def load_path(self):
        return self._load_path

    @property
    def prefix(self):
        return self._prefix

    @property
    def recurse(self):
        return self._recurse

    def load_from_module(self, module):
        '''Load user checks from module.

        This method tries to load the test registry from a given module and
        instantiates all the tests in the registry. The instantiated checks
        are validated before return.
        '''
        registry = getattr(module, '_rfm_test_registry', None)
        if registry:
            self._unset_vars.update(registry.setvars(self._external_vars))

        reset_sysenv = self._skip_prgenv_check << 1 | self._skip_system_check
        if registry:
            candidate_tests = registry.instantiate_all(reset_sysenv,
                                                       self._external_vars)
            self._unset_vars.update(registry.unset_vars)
        else:
            candidate_tests = []

        # Post-instantiation validation of the candidate tests
        final_tests = []
        for c in candidate_tests:
            if not self._validate_check(c):
                continue

            # Get the original filename in case of a different module name
            if module.__name__ == c.__module__:
                testfile = module.__file__
            else:
                testfile = inspect.getfile(c.__class__)

            try:
                conflicted = self._loaded[c.unique_name]
            except KeyError:
                self._loaded[c.unique_name] = testfile
                final_tests.append(c)
            else:
                if not c.is_fixture():
                    raise NameConflictError(
                        f'test {c.unique_name!r} from {testfile!r} '
                        f'is already defined in {conflicted!r}'
                    )

        getlogger().debug(f'  > Loaded {len(final_tests)} test(s)')
        return final_tests

    def load_from_file(self, filename, force=False, *, warn_invalid=False):
        filename = os.path.abspath(filename)
        if not self._validate_source(filename):
            if warn_invalid:
                getlogger().warning(
                    f"skipping file {osext.relpath_subdir(filename)!r}: "
                    f"not a test file; test files must use the "
                    f"'simple_test' name"
                )

            return []

        try:
            return self.load_from_module(util.import_module_from_file(
                filename, force=force, load_parents=True
            ))
        except Exception:
            exc_info = sys.exc_info()
            if not is_severe(*exc_info):
                # Simply skip the file in this case
                getlogger().warning(
                    f"skipping test file {osext.relpath_subdir(filename)!r}: "
                    f"{what(*exc_info)}\n"
                    f"rerun with '-v' for a backtrace"
                )
                getlogger().verbose(traceback.format_exc())
                return []
            else:
                raise

    def load_from_dir(self, dirname, recurse=False, force=False):
        checks = []
        for entry in os.scandir(dirname):
            if recurse and entry.is_dir():
                checks += self.load_from_dir(entry.path, recurse, force)

            if (entry.name.startswith('.') or
                not entry.name.endswith('.py') or
                not entry.is_file()):
                continue

            checks += self.load_from_file(entry.path, force)

        return checks

    @time_function
    def load_all(self, force=False):
        '''Load all checks in self._load_path.

        If a prefix exists, it will be prepended to each path.

        :arg force: Force reloading of test files.
        :returns: The list of loaded tests.
        '''
        checks = []
        for d in self._load_path:
            getlogger().debug(f'Looking for tests in {d!r}')
            if not os.path.exists(d):
                getlogger().warning(f'check path {d!r} does not exist')
                continue

            if os.path.isdir(d):
                checks += self.load_from_dir(d, self._recurse, force)
            else:
                # Files passed explicitly are expected to be test files
                checks += self.load_from_file(
                    d, force, warn_invalid=not self._recurse
                )

        return checks
