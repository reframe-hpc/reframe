# Copyright 2016-2024 Swiss National Supercomputing Centre (CSCS/ETH Zurich)
# ReFrame Project Developers. See the top-level LICENSE file for details.
#
# SPDX-License-Identifier: BSD-3-Clause

import os
import pytest
import shutil
import unittest.mock as mock

import reframe as rfm
import reframe.frontend.loader as loader_mod
from reframe.core.exceptions import ReframeSyntaxError
from reframe.frontend.loader import RegressionCheckLoader


@pytest.fixture
def loader():
    return RegressionCheckLoader(['.'])


@pytest.fixture
def loader_with_path():
    return RegressionCheckLoader(
        ['unittests/resources/checks', 'unittests/foobar']
    )


@pytest.fixture
def loader_with_path_tmpdir(tmp_path):
    test_dir_a = tmp_path / 'a'
    test_dir_b = tmp_path / 'b'
    os.mkdir(test_dir_a)
    os.mkdir(test_dir_b)
    test_a = 'unittests/resources/checks/emptycheck.py'
    test_b = 'unittests/resources/checks/hellocheck.py'
    shutil.copyfile(test_a, test_dir_a / 'test.py')
    shutil.copyfile(test_b, test_dir_b / 'test.py')
    return RegressionCheckLoader(
        [test_dir_a.as_posix(), test_dir_b.as_posix()]
    )


def test_load_file_relative(loader):
    checks = loader.load_from_file('unittests/resources/checks/emptycheck.py')
    assert 1 == len(checks)
    assert checks[0].name == 'EmptyTest'


def test_load_file_absolute(loader):
    checks = loader.load_from_file(
        os.path.abspath('unittests/resources/checks/emptycheck.py')
    )
    assert 1 == len(checks)
    assert checks[0].name == 'EmptyTest'


def test_load_recursive(loader):
    checks = loader.load_from_dir('unittests/resources/checks', recurse=True)
    assert 13 == len(checks)


def test_load_all(loader_with_path):
    checks = loader_with_path.load_all()
    assert 12 == len(checks)


def test_load_error(loader):
    with pytest.raises(OSError):
        loader.load_from_file('unittests/resources/checks/foo.py')


def test_load_bad_init(loader):
    tests = loader.load_from_file(
        'unittests/resources/checks_unlisted/bad_init_check.py'
    )
    assert 0 == len(tests)


def test_load_fixtures(loader):
    tests = loader.load_from_file(
        'unittests/resources/checks_unlisted/fixtures_simple.py'
    )
    assert 5 == len(tests)


def test_load_indexed_refs(loader):
    # Assert that tests with indexed references are loaded without errors
    tests = loader.load_from_file(
        'unittests/resources/checks_unlisted/indexed_refs.py'
    )
    assert 2 == len(tests)


def test_existing_module_name(loader, tmp_path):
    test_file = tmp_path / 'os.py'
    shutil.copyfile('unittests/resources/checks/emptycheck.py', test_file)
    checks = loader.load_from_file(test_file)
    assert 1 == len(checks)
    assert checks[0].name == 'EmptyTest'


def test_same_filename_different_path(loader_with_path_tmpdir):
    checks = loader_with_path_tmpdir.load_all()
    assert 3 == len(checks)


def test_special_test():
    with pytest.raises(ReframeSyntaxError):
        @rfm.simple_test
        class TestOverride(rfm.RegressionTest):
            def setup(self, partition, environ, **job_opts):
                super().setup(partition, environ, **job_opts)

    with pytest.raises(ReframeSyntaxError):
        @rfm.simple_test
        class TestOverrideRunOnly(rfm.RunOnlyRegressionTest):
            def setup(self, partition, environ, **job_opts):
                super().setup(partition, environ, **job_opts)

    with pytest.raises(ReframeSyntaxError):
        @rfm.simple_test
        class TestOverrideCompileOnly(rfm.CompileOnlyRegressionTest):
            def setup(self, partition, environ, **job_opts):
                super().setup(partition, environ, **job_opts)

    @rfm.simple_test
    class TestSimple(rfm.RegressionTest):
        pass

    @rfm.simple_test
    class TestSpecial(rfm.RegressionTest, special=True):
        def setup(self, partition, environ, **job_opts):
            super().setup(partition, environ, **job_opts)

    @rfm.simple_test
    class TestSpecialRunOnly(rfm.RunOnlyRegressionTest,
                             special=True):
        def setup(self, partition, environ, **job_opts):
            super().setup(partition, environ, **job_opts)

    @rfm.simple_test
    class TestSpecialCompileOnly(rfm.CompileOnlyRegressionTest,
                                 special=True):
        def setup(self, partition, environ, **job_opts):
            super().setup(partition, environ, **job_opts)

    with pytest.raises(ReframeSyntaxError):
        @rfm.simple_test
        class TestSpecialDerived(TestSpecial):
            def setup(self, partition, environ, **job_opts):
                super().setup(partition, environ, **job_opts)


def test_relative_import_outside_rfm_prefix(loader, tmp_path):
    # If a test file resides under the reframe installation prefix, it will be
    # imported as a hierarchical module. If not, we want to make sure that
    # reframe will still load its parent modules

    shutil.copytree(
        os.path.abspath('unittests/resources/checks_unlisted/testlib'),
        tmp_path / 'testlib', dirs_exist_ok=True
    )
    tests = loader.load_from_file(str(tmp_path / 'testlib' / 'simple.py'))
    assert len(tests) == 2

    # Test nested library tests
    tests = loader.load_from_file(
        str(tmp_path / 'testlib' / 'nested' / 'dummy.py')
    )
    assert len(tests) == 2


def test_load_file_without_registered_tests(loader):
    assert not loader._validate_source(
        'unittests/resources/checks/pinnedcheck.py'
    )


@pytest.mark.parametrize('source,valid', [
    ('import reframe as rfm\n@rfm.simple_test\nclass T: pass', True),
    ('from reframe import simple_test\n@simple_test\nclass T: pass', True),
    ('from reframe import simple_test as st\n@st\nclass T: pass', True),
    ('from reframe import *\n@simple_test\nclass T: pass', True),
    ('from reframefoo import simple_test\n@simple_test\nclass T: pass',
     False),
    ('import reframe as rfm\nrfm.simple_test(T)', True),
    ('from reframe import simple_test as st\nst(T)', True),
    ('import reframe as rfm\nclass T(rfm.RegressionTest): pass', False),
    ('@simple_test\nclass T: pass', False),
    ('from foo import simple_test\n@simple_test\nclass T: pass', False),

    # Any read of `simple_test` counts
    ('import reframe as rfm\nrfm.simple_test', True),
    ('import reframe as rfm\nregister = rfm.simple_test', True),
    ('from reframe import simple_test\nregister(simple_test)', True),
    ('import reframe\nreframe.simple_test(T)', True),
    ('import reframe.core.decorators as d\nd.simple_test(T)', True),
    ('import reframe.core.decorators\n'
     'reframe.core.decorators.simple_test(T)', True),
    ('from reframe.core import decorators\ndecorators.simple_test(T)', True),
    ('def f():\n    import reframe as rfm\n    rfm.simple_test', True),

    # `simple_test` must come from ReFrame and must be read
    ('foo.simple_test(T)', False),
    ('import foo\nfoo.simple_test(T)', False),
    ('import reframe as rfm\nfoo.simple_test(T)', False),
    ('from . import reframe\nreframe.simple_test(T)', False),
    ('import reframe as rfm\nrfm.simple_test = None', False),
    ('from reframe import simple_test\nsimple_test = 1', False),
    ('from reframe import simple_test\n__all__ = ["simple_test"]', False),
])
def test_validate_source(loader, tmp_path, source, valid):
    test_file = tmp_path / 'test.py'
    test_file.write_text(source)
    assert loader._validate_source(str(test_file)) == valid


@pytest.fixture
def logger(monkeypatch):
    logger = mock.MagicMock()
    monkeypatch.setattr(loader_mod, 'getlogger', lambda: logger)
    return logger


@pytest.mark.parametrize('recurse,warn', [(False, True), (True, False)])
def test_load_explicit_file_without_tests(logger, recurse, warn):
    loader = RegressionCheckLoader(
        ['unittests/resources/checks/pinnedcheck.py'], recurse=recurse
    )
    assert loader.load_all() == []
    assert logger.warning.called == warn


def test_load_dir_without_warnings(logger):
    loader = RegressionCheckLoader(['unittests/resources/checks'])
    loader.load_all()

    # Other files in this directory warn for unrelated reasons, so we
    # explicitly check for the warning message
    assert not any('not a test file' in str(c)
                   for c in logger.warning.call_args_list)
