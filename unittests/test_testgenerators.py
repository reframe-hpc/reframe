# Copyright 2016-2024 Swiss National Supercomputing Centre (CSCS/ETH Zurich)
# ReFrame Project Developers. See the top-level LICENSE file for details.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest

import reframe as rfm
from reframe.core.schedulers import AlwaysIdleNode
import reframe.frontend.executors as executors
import reframe.frontend.filters as filters
import reframe.utility.sanity as sn
from reframe.frontend.testgenerators import (distribute_tests,
                                             parameterize_tests, repeat_tests)
from reframe.frontend.loader import RegressionCheckLoader


@pytest.fixture
def sys0_exec_ctx(make_exec_ctx_g):
    yield from make_exec_ctx_g(system='sys0')


def test_distribute_testcases(sys0_exec_ctx):
    loader = RegressionCheckLoader([
        'unittests/resources/checks_unlisted/distribute.py'
    ])
    testcases = executors.generate_testcases(loader.load_all())
    testcases = filter(
        filters.have_any_name(['Simple']), testcases
    )

    testcases = list(testcases)
    assert len(testcases) == 4
    count = sum(map(
        lambda x: x.partition.fullname == 'sys0:p0', testcases
    ))
    assert count == 2
    count = sum(map(
        lambda x: x.partition.fullname == 'sys0:p1', testcases
    ))
    assert count == 2

    node_map = {
        'sys0:p0': [
            AlwaysIdleNode('n1'),
            AlwaysIdleNode('n2')
        ],
        'sys0:p1': [AlwaysIdleNode('n3')]
    }
    new_cases = distribute_tests(testcases, node_map)

    assert len(new_cases) == 6
    count = sum(map(
        lambda x: x.partition.fullname == 'sys0:p0', new_cases
    ))
    assert count == 4
    count = sum(map(
        lambda x: x.partition.fullname == 'sys0:p1', new_cases
    ))
    assert count == 2

    def sys0p0_nodes():
        for nodelist in (['n1'], ['n1'], ['n2'], ['n2']):
            yield nodelist

    nodelist_iter = sys0p0_nodes()
    for tc in new_cases:
        nodes = getattr(tc.check, '.nid')
        if tc.partition.fullname == 'sys0:p0':
            assert nodes == next(nodelist_iter)
        else:
            assert nodes == ['n3']

    with pytest.raises(StopIteration):
        next(nodelist_iter)


def test_distribute_testcases_node_priority(sys0_exec_ctx):
    class BusyNode:
        def __init__(self, name):
            self.name = name

        def in_statex(self, state):
            return state == 'allocated'

    loader = RegressionCheckLoader([
        'unittests/resources/checks_unlisted/distribute.py'
    ])
    testcases = executors.generate_testcases(loader.load_all())
    testcases = filter(
        filters.have_any_name(['Simple']), testcases
    )
    testcases = [
        tc for tc in testcases
        if tc.partition.fullname == 'sys0:p0'
    ]

    node_map = {
        'sys0:p0': [
            BusyNode('n1'),
            AlwaysIdleNode('n2')
        ]
    }

    new_cases = distribute_tests(testcases, node_map)

    nodes = [
        getattr(tc.check, '.nid')[0]
        for tc in new_cases
    ]

    assert nodes == ['n2', 'n2', 'n1', 'n1']


def test_repeat_testcases():
    loader = RegressionCheckLoader([
        'unittests/resources/checks/hellocheck.py'
    ])
    testcases = executors.generate_testcases(loader.load_all())
    assert len(testcases) == 2

    testcases = repeat_tests(testcases, 10)
    assert len(testcases) == 20


@pytest.fixture
def HelloTest():
    class _HelloTest(rfm.RunOnlyRegressionTest):
        message = variable(str, value='world')
        number = variable(int, value=1)
        x = parameter([1, 2], type=int)
        valid_systems = ['*']
        valid_prog_environs = ['*']
        executable = 'echo'
        executable_opts = ['hello']

        @run_before('run')
        def set_message(self):
            self.executable_opts += [self.message, str(self.number)]

        @sanity_function
        def validate(self):
            return sn.assert_found(rf'hello {self.message} {self.number}',
                                   self.stdout)

    return _HelloTest


def test_parameterize_tests(HelloTest):
    testcases = executors.generate_testcases(
        [HelloTest(variant_num=i) for i in range(HelloTest.num_variants)]
    )
    assert len(testcases) == 2
    testcases = parameterize_tests(
        testcases, {'message': ['x', 'y'],
                    '_HelloTest.number': [1, '2', 3],
                    '_HelloTest.x': [3, 4, 5],
                    'UnknownTest.var': 3,
                    'unknown': 1}
    )
    assert len(testcases) == 18
